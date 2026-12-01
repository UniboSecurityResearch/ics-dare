#!/usr/bin/env python3
"""Diffusion-based adversarial purification (DiffPure) for the ICS detectors.

Five sub-commands, run from the repository root (`<command> --help` lists the options):

  calibrate   purify, re-choose theta and window of the defended detector, score the final part
  attack      PGD + EOT against a defense written by calibrate (purification/attack.py)
  per-attack  detection of whole final-split attacks without an attacker (purification/per_attack.py)
  conceal     black-box concealment of the final-split attacks (Erba et al.)
  evaluate    a defense against no attack / concealed series / white-box concealment

calibrate: for each level (t* for DiffPure) every instance window is purified, the
threshold and window of the DEFENDED detector are re-chosen with main_train.py's own
procedure, and the detector is scored on the final part of the test file over several
independent purification draws. Writes <tag>.json, defense_<tag>.json per level and
summary.csv. Level 0 (no defense) must reproduce the values stored in the model .json,
otherwise the command exits with code 3 and nothing downstream is trusted.

attack: full gradients through the whole purification, a surrogate process, BPDA or a
defense-blind attacker; evasion or false alarm. It changes past readings too (a worst
case, not realisable per Erba et al. RICSS 2024). conceal (replay, attacker autoencoder)
and evaluate --whitebox (Erba & Tippenhauer, DIMVA 2023) change only the current
readings of the controlled PLCs (both in purification/concealment_eval.py).

attack, per-attack and evaluate take the purifier, the window geometry (context,
look-ahead) and the defended theta and window from the defense_*.json (--defense); their
--diffusion, --steps, --sampler, --context, --lookahead and --target-offset are not used.

Purifiers (calibrate --purifier): diffpure (default), smooth, quantize, score, bounded,
magnet, defensegan, stageimpute (purification/purifiers.py); variants: --observed raw (A),
--keep-actuators (B). --lookahead defaults to 0 (causal purifier); pass the report of
purification/check_denoiser.py to use the look-ahead it chose.

    python3 main_purification.py calibrate --dataset SWAT-CLEAN \
        --model-dir models/swatchrono_ae_s7 --diffusion models/diffusion_swat \
        --lookahead outputs/purification/denoiser_check/check.json \
        --t-star 0 20 50 100 150 200 300 --steps 10 --out outputs/purification/ae_s7/calib

The whole sequence, from training the diffusion model to the evaluation:
purification/README.md, "From a fresh checkout".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from adversarial.targets import actuator_indices
import attack_table
from adversarial.targets import infer_attack_labels
from evaluation import summary as ipal_summary
from purification.calibration import (build_splits, check_reproduction, detection_metrics, fixed_point, grid_search,
                                      ipal_final_metrics)
from purification.common import GRIDS, git_state, load_data, load_detector, load_purifier, purifier_from_spec
from purification.purifiers import KINDS as PURIFIER_KINDS, parse_options, purifier_tag
from purification.instances import Scorer, make_geometry


def add_common(ap):
    ap.add_argument("--dataset", default="SWAT-CLEAN")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--diffusion", default=None, help="folder written by main_train_diffusion.py")
    ap.add_argument("--steps", type=int, default=10, help="denoising steps K (respaced DDPM)")
    ap.add_argument("--sampler", choices=["ddpm", "ddim", "noise"], default="ddpm",
                    help="noise = ablation: forward noise of t* only, no denoiser")
    ap.add_argument("--context", type=int, default=128,
                    help="minimum purified window length (default 128, the window main_train_diffusion.py "
                         "trains on by default)")
    ap.add_argument("--lookahead", default="0",
                    help="purifier look-ahead d in rows, or a check.json written by "
                         "purification/check_denoiser.py (its chosen_lookahead)")
    ap.add_argument("--target-offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cal = sub.add_parser("calibrate", help="purify, re-choose theta and window, score on the final split")
    add_common(cal)
    cal.add_argument("--purifier", choices=list(PURIFIER_KINDS), default="diffpure",
                     help="purification method (purification.purifiers); diffpure = phase 1-2")
    cal.add_argument("--t-star", type=int, nargs="+", default=None, help="diffpure: the t* to calibrate")
    cal.add_argument("--levels", type=float, nargs="+", default=None,
                     help="the other purifiers: the strengths to calibrate (meaning per method, see "
                          "purification/purifiers.py); 0 = no purification, checked against the stored detector")
    cal.add_argument("--purifier-model", default=None,
                     help="magnet / defensegan: the folder written by main_train_purifier.py")
    cal.add_argument("--purifier-opt", nargs="*", default=None, metavar="KEY=VALUE",
                     help="method options, e.g. n_langevin=10 step_ratio=0.1 (score), t_density=10 n_iter=10 "
                          "(bounded), restarts=4 iters=50 lr=0.05 (defensegan), steps=20 resample=1 samples=1 "
                          "groups=stage|FILE.json (stageimpute)")
    cal.add_argument("--grid", choices=sorted(GRIDS), default="train")
    cal.add_argument("--metric", default=None, help="default: the model's selection metric")
    cal.add_argument("--max-fpr", type=float, default=None, help="default: the model's FPR cap")
    cal.add_argument("--draws", type=int, default=5,
                     help="independent purification draws on the final split (0: the selection draw only)")
    cal.add_argument("--keep-actuators", action="store_true",
                     help="purify the sensors only: the actuator channels stay as observed "
                          "(treated as known during the denoising, see purification.purifier.Purifier)")
    cal.add_argument("--observed", choices=["purified", "raw"], default="purified",
                     help="what the prediction is compared with: the purified target row (default, "
                          "DiffPure) or the row as observed (the model input is purified either way; "
                          "see purification.instances)")
    cal.add_argument("--overwrite", action="store_true",
                     help="recompute a calibration that is already finished in --out (summary.csv exists)")
    cal.add_argument("--operating-point", choices=["search", "percentile", "stored"], default="search",
                     help="search (default): re-choose percentile and window with main_train's grid "
                          "search; percentile: the undefended detector's percentile and window, theta = "
                          "that quantile of the DEFENDED validation scores; stored: the undefended "
                          "detector's theta and window as they are (no calibration at all)")
    att = sub.add_parser("attack", help="PGD + EOT against a defended detector (a defense_*.json)")
    add_common(att)
    from purification.attack import add_attack_args
    add_attack_args(att)
    per = sub.add_parser("per-attack", help="detection of every whole attack of the final split, no attacker")
    add_common(per)
    from purification.per_attack import add_per_attack_args
    add_per_attack_args(per)
    from purification.concealment_eval import add_conceal_args, add_evaluate_args
    con = sub.add_parser("conceal", help="black-box concealment of the final-split attacks (Erba et al.)")
    add_conceal_args(con)
    ev = sub.add_parser("evaluate", help="a defense against no attack / concealed series / white-box concealment")
    add_common(ev)
    add_evaluate_args(ev)
    return ap.parse_args(argv)


def resolve_lookahead(spec: str) -> int:
    """An integer, or the chosen_lookahead of a check_denoiser.py report (which must
    have passed its gate)."""
    try:
        return int(spec)
    except ValueError:
        with open(spec) as fd:
            check = json.load(fd)
        if not check.get("passed"):
            raise SystemExit(f"{spec}: the denoiser check did not pass")
        return int(check["chosen_lookahead"])


def calibration_tag(t_star: int, n_steps: int, sampler: str, keep_actuators: bool = False,
                    observed: str = "purified", operating_point: str = "search",
                    kind: str = "diffpure", level: float = None) -> str:
    """Name of the calibration record / defense file (defense_<tag>.json); the launchers
    build the same names (tag() in slurm/purification_phase*.sh). DiffPure keeps the
    phase-2 names (tstar<t*>_k<K>_<sampler>); the other methods are <kind>_l<level>."""
    base = purifier_tag(kind, t_star if kind == "diffpure" else level, n_steps, sampler)
    return (base + ("_keepact" if keep_actuators else "")
            + ("_rawobs" if observed == "raw" else "")
            + {"search": "", "percentile": "_oppct", "stored": "_opstored"}[operating_point])


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _num(x) -> str:
    return "-" if x is None else f"{x:.1f}"


def calibrate(args) -> int:
    out = Path(args.out)
    # summary.csv is written last: its presence means a finished calibration. An
    # interrupted one (no summary.csv) is computed again, so a failed job can be resubmitted.
    if (out / "summary.csv").exists() and not args.overwrite:
        raise SystemExit(f"{out}/summary.csv exists: this calibration is done; use a new --out or --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    tf.random.set_seed(args.seed)
    model, model_type, history, params, name = load_detector(args.model_dir)
    lookahead = resolve_lookahead(args.lookahead)
    geom = make_geometry(model_type, history, args.target_offset, args.context, lookahead)
    x_train, x_test, y_test, cols = load_data(args.dataset)
    splits = build_splits(args.dataset, x_train, x_test, y_test, geom)
    # documented attack ids of every test row, for the IPAL metrics of the final part
    attack_ids = attack_table.row_ids(args.dataset, infer_attack_labels(args.dataset, y_test), strict=False)
    percentiles, windows = GRIDS[args.grid]
    metric = args.metric or (params.get("threshold_selection_metric") or ["F1"])[0]
    max_fpr = args.max_fpr if args.max_fpr is not None else params.get("threshold_max_fpr", 0.05)
    print(f"{name}: {model_type} history={history} window length Lw={geom.length}, look-ahead {geom.lookahead}; "
          f"validation {len(splits.val_targets)}, tuning {len(splits.tune_targets)} "
          f"(offset {splits.tune_offset}), final {len(splits.final_targets)} (offset {splits.final_offset}) "
          f"targets; grid={args.grid} metric={metric} max_fpr={max_fpr}", flush=True)
    stored_theta = params.get("best_theta")
    stored_window = params.get("best_window")
    summary = []
    status = 0
    keep = actuator_indices(cols) if args.keep_actuators else None
    raw = args.observed == "raw"
    if args.operating_point != "search" and (params.get("threshold_percentile") is None
                                             or stored_window is None or stored_theta is None):
        raise SystemExit("--operating-point: the model .json has no stored percentile/window/theta")
    kind = args.purifier
    if kind == "diffpure":
        if not args.t_star or args.levels:
            raise SystemExit("diffpure: give --t-star (not --levels)")
        levels = [int(t) for t in args.t_star]
    else:
        if not args.levels or args.t_star:
            raise SystemExit(f"{kind}: give --levels (not --t-star)")
        levels = [float(v) for v in args.levels]
    options = parse_options(args.purifier_opt)
    if kind == "stageimpute" and not raw:
        # the imputed row compared with itself: the anomaly would leave the score, as with DiffPure
        raise SystemExit("stageimpute imputes every stage from the others: the detector must compare with the "
                         "row as observed (--observed raw)")
    for li, level in enumerate(levels):
        started = time.time()
        if kind == "diffpure":
            t_star = level
            purifier, diff_cfg = load_purifier(args.diffusion, t_star, args.steps, args.sampler, keep)
            seed0 = args.seed * 1000 + t_star
        else:
            purifier = purifier_from_spec(kind, level, diffusion=args.diffusion, purifier_model=args.purifier_model,
                                          options=options, keep_channels=keep, x_train=x_train, cols=cols)
            diff_cfg = None
            t_star = purifier.t_star
            seed0 = args.seed * 1000 + 500 + li
        scorer = Scorer(model, purifier, geom, args.batch, raw_observed=raw)
        tag = calibration_tag(t_star, purifier.n_steps, args.sampler, bool(keep), args.observed, args.operating_point,
                              kind=kind, level=level)

        def scores(series, targets, draw, part):
            return scorer.errors(series, targets, seed_base=(seed0 * 100 + draw) * 10 + part).mean(axis=1)

        val = scores(splits.x_train, splits.val_targets, 0, 0)
        tune = scores(splits.x_test, splits.tune_targets, 0, 1)
        final0 = scores(splits.x_test, splits.final_targets, 0, 2)
        if args.operating_point == "search":
            res = grid_search(val, tune, splits.tune_labels, final0, splits.final_labels, model_type,
                              percentiles, windows, metric, max_fpr)
        else:
            res = fixed_point(val, tune, splits.tune_labels, final0, splits.final_labels, model_type,
                              float(params["threshold_percentile"]), int(stored_window),
                              theta=(float(stored_theta) if args.operating_point == "stored" else None),
                              metric=metric)
        record = dict(model=name, model_dir=args.model_dir, model_type=model_type, history=history,
                      geometry=dict(length=geom.length, offset=geom.offset, context=args.context,
                                    lookahead=geom.lookahead, lookahead_source=args.lookahead),
                      purifier=purifier.describe(), purifier_kind=kind, level=level, diffusion=args.diffusion,
                      purifier_model=args.purifier_model, purifier_options=options,
                      diffusion_best_step=(diff_cfg or {}).get("best_step"),
                      grid=args.grid, metric=metric, max_fpr=max_fpr, selection=res,
                      observed=args.observed, operating_point=args.operating_point,
                      git=git_state())
        if purifier.identity:
            ok, msg = check_reproduction(res, params)
            print(msg, flush=True)
            print(f"level 0 (no purification) reproduces the stored detector: {'YES' if ok else 'NO'}", flush=True)
            record["reproduces_stored"] = ok
            if not ok:
                status = 3
        # fresh, independent draws on the final split (the selection used draw 0)
        draws, fixed = [], []
        # fresh draws for a stochastic purifier; --draws 0 reuses the selection draw (cheaper,
        # when only theta / window are needed)
        finals = ([scores(splits.x_test, splits.final_targets, d, 2) for d in range(1, args.draws + 1)]
                  if purifier.stochastic and args.draws > 0 else [final0])
        ipal_draws = []
        for s in finals:
            draws.append(detection_metrics(s, splits.final_labels, res["theta"], res["window"], model_type))
            fixed.append(detection_metrics(s, splits.final_labels, stored_theta, stored_window, model_type))
            # detected attacks, time to detection, separate false alarms, time-aware F1 (evaluation/)
            ipal_draws.append(ipal_summary(ipal_final_metrics(s, splits.final_targets, attack_ids, args.dataset,
                                                              res["theta"], res["window"], model_type)))
        agg = lambda rows, k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))

        def ipal_mean(key):
            """Mean over the draws where the metric is defined (a draw without any
            detected attack has no time to detection); None if it is defined in none."""
            values = [r[key] for r in ipal_draws if r.get(key) is not None and np.isfinite(r[key])]
            return float(np.mean(values)) if values else None

        record["final_draws"] = draws
        record["final_draws_stored_threshold"] = fixed
        record["final_draws_ipal"] = ipal_draws
        record["runtime_seconds"] = time.time() - started
        with open(out / f"{tag}.json", "w") as fd:
            json.dump(record, fd, indent=1, default=float)
        defense = dict(model_dir=args.model_dir, model=name, model_type=model_type, history=history,
                       target_offset=args.target_offset, context=args.context, lookahead=geom.lookahead,
                       diffusion=args.diffusion, purifier_kind=kind, level=level,
                       purifier_model=args.purifier_model, purifier_options=options,
                       t_star=t_star, steps=(args.steps if kind == "diffpure" else purifier.n_steps),
                       sampler=(args.sampler if kind == "diffpure" else kind),
                       keep_actuators=bool(keep), observed=args.observed, operating_point=args.operating_point,
                       theta=res["theta"], window=res["window"], percentile=res["percentile"],
                       calibration=str(out / f"{tag}.json"))
        with open(out / f"defense_{tag}.json", "w") as fd:
            json.dump(defense, fd, indent=1)
        f1m, f1s = agg(draws, "f1")
        rm, rs = agg(draws, "recall")
        fm, fs = agg(draws, "fpr")
        f1o, _ = agg(fixed, "f1")
        row = dict(purifier=kind, level=level, t_star=t_star, steps=purifier.n_steps, observed=args.observed,
                   operating_point=args.operating_point, percentile=res["percentile"], window=res["window"],
                   theta=res["theta"], tune_f1=res["tune"]["f1"], final_f1=f1m, final_f1_std=f1s,
                   final_recall=rm, final_recall_std=rs, final_fpr=fm, final_fpr_std=fs,
                   final_f1_stored_threshold=f1o,
                   final_scenarios=ipal_mean("Detected-Scenarios-Percent"),
                   final_ttd=ipal_mean("Average-Time-to-Detection"),
                   final_fpa=ipal_mean("FPA"), final_etaf1=ipal_mean("eTaF1"),
                   seconds=record["runtime_seconds"])
        summary.append(row)
        print(f"{kind} level {level:g} (K={purifier.n_steps}): pct={res['percentile']} w={res['window']} "
              f"theta={res['theta']:.5g} | tune F1 {res['tune']['f1']:.4f} | final F1 {f1m:.4f}+-{f1s:.4f} "
              f"recall {rm:.4f} FPR {fm:.4f} | attacks detected {_pct(row['final_scenarios'])} "
              f"false alarms {_num(row['final_fpa'])} | with the undefended theta/window: F1 {f1o:.4f} "
              f"| {record['runtime_seconds']:.0f}s", flush=True)
    import csv
    with open(out / "summary.csv", "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    return status


# Options of add_common that attack, per-attack and evaluate do not use: they read the
# purifier, context, look-ahead and offset from the --defense file.
DEFENSE_FILE_OPTIONS = ("diffusion", "steps", "sampler", "context", "lookahead", "target_offset")


def warn_ignored(args) -> None:
    if args.cmd not in ("attack", "per-attack", "evaluate"):
        return
    probe = parse_args(["calibrate", "--model-dir", "x", "--out", "x"])  # the defaults of add_common
    changed = [k for k in DEFENSE_FILE_OPTIONS if hasattr(args, k) and getattr(args, k) != getattr(probe, k)]
    if changed:
        print(f"WARNING: {args.cmd} takes {', '.join('--' + k.replace('_', '-') for k in changed)} from the "
              f"--defense file; the values given here are ignored", flush=True)


def main() -> int:
    args = parse_args()
    warn_ignored(args)
    if args.cmd == "calibrate":
        return calibrate(args)
    if args.cmd == "per-attack":
        from purification.per_attack import run_per_attack
        return run_per_attack(args)
    if args.cmd == "conceal":
        from purification.concealment_eval import run_conceal
        return run_conceal(args)
    if args.cmd == "evaluate":
        from purification.concealment_eval import run_evaluate
        return run_evaluate(args)
    from purification.attack import run_attack
    return run_attack(args)


if __name__ == "__main__":
    sys.exit(main())
