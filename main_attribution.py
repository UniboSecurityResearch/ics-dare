#!/usr/bin/env python3
"""Attribution of a detector's alarms to the manipulated features (attribution/README.md).

For every attack of the test file (attack_table.py: the documented attacks and the
features each one manipulates) and every method (attribution/explain.py), explains
--samples consecutive scored rows from the attack start ("ideal" timing) and from the
detector's first alarm in the attack ("real" timing, theta and window of the model
.json), then ranks every manipulated feature among all features (attribution/ranking.py),
as Fung et al., "Attributions for ML-based ICS anomaly detection: from theory to
practice", NDSS 2024.

    python3 main_attribution.py --model-dir models/swatchrono_cnn_s7
    python3 main_attribution.py --model-dir models/swatchrono_cnn_s7 --methods MSE SM --attacks 1 8 28
    # the same attacks under an adversarial attack or a concealment (attribution under attack):
    python3 main_attribution.py --model-dir models/swatchrono_cnn_s7 \\
        --series outputs/adversarial/<run>/<attack>/evasion/changed_rows.npz

    # the TEP manipulations of Fung et al., one at a time (slurm/tep_manipulations.sbatch runs all):
    python3 main_attribution.py --model-dir models/tep_cnn_s7 --dataset TEP:line_p5s_s7

Outputs (--out, default outputs/attribution/<model folder>/<dataset>/<clean | series name>;
python3 -m tools.attribution_summary merges the ranks.csv of many runs):
  ranks.csv           one row per (timing, attack, manipulated feature, method)
  summary.csv         per (timing, method): mean ranks, share of features ranked first / in the top 5
  scores_<timing>.npz per attack and method the per-feature scores of the explained rows
                      ("<method>/<attack id>", (N, d)) and the rows ("rows/<attack id>")
  config.json         settings, detector, missed attacks, git commit
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import attack_table
from data_loader import dataset_arg
from adversarial.context import ModelAdapter
from adversarial.detector import repo_cached_detect
from adversarial.errors import instance_detection_scores, model_errors_numpy
from adversarial.targets import actuator_indices, infer_attack_labels
from attribution.explain import (METHODS, DetectorExplainer, aggregate, background_subset, benign_windows,
                                 explain_rows)
from attribution.ranking import ensemble, first_detection, sample_rows, timing_ranks
import splits

RANK_KEYS = ("rank_first", "rank_mean", "rank_best", "rank_tavg")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dataset", default="SWAT-CLEAN", type=dataset_arg,
                    help="a dataset with an attack table (attack_table.py): SWAT(-CLEAN), WADI(-CLEAN), "
                         "BATADAL, BATADAL-2, BATADAL-2-WB, HAI, TEP or TEP:<manipulation>")
    ap.add_argument("--methods", nargs="+", default=["MSE", "SM", "SG", "IG", "EG", "LEMNA"], choices=METHODS,
                    help="SHAP needs the shap package (not in the container)")
    ap.add_argument("--attacks", nargs="*", type=int, default=None,
                    help="documented attack numbers (attack_table.py; default: every attack of --part)")
    ap.add_argument("--part", choices=["all", "tune", "final"], default="all",
                    help="explain the attacks that start in this part of the test file (splits.py)")
    ap.add_argument("--timing", nargs="+", choices=["ideal", "real"], default=["ideal", "real"])
    ap.add_argument("--samples", type=int, default=150, help="consecutive rows explained per attack")
    ap.add_argument("--lemna-rows", type=int, default=20,
                    help="LEMNA explains only the first N of the --samples rows of each attack (about 5-20 s "
                         "per row on the CPU); 0: all of them")
    ap.add_argument("--ensemble", nargs="*", default=None,
                    help="methods averaged into the 'ensemble' ranking (all must be in --methods); default: "
                         "those of MSE SM LEMNA that are in --methods, if at least two (Fung et al. averaged "
                         "MSE SM and their LEMNA: --ensemble MSE SM LEMNA-FUNG); "
                         "--ensemble with no name: none"),
    ap.add_argument("--series", default=None,
                    help="explain an attacked series instead of the clean test file: changed_rows.npz "
                         "(main_adversarial.py --save-series changed) or a .npz with rows / x_adv "
                         "(main_purification.py conceal, evaluate --whitebox)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-full", action="store_true",
                    help="also save the attributions over the input window (N, L, d)")
    return ap.parse_args(argv)


def load_series(path: str, x_test: np.ndarray, cols) -> np.ndarray:
    """The test series with the rows changed by an attack (scaled like x_test)."""
    series = np.array(x_test, copy=True)
    with np.load(path, allow_pickle=False) as z:
        if "row_indices" in z and "adversarial_scaled" in z:  # adversarial/evaluation.py
            rows, values = z["row_indices"], z["adversarial_scaled"]
            names = z["sensor_cols"] if "sensor_cols" in z else None
        elif "rows" in z and "x_adv" in z:  # purification/concealment_eval.py
            rows, values = z["rows"], z["x_adv"]
            names = z["feature_names"] if "feature_names" in z else None
        else:
            raise SystemExit(f"{path}: neither changed_rows (row_indices, adversarial_scaled) nor rows / x_adv")
    if names is not None and [str(c) for c in names] != [str(c) for c in cols]:
        raise SystemExit(f"{path}: different features from the test file")
    series[np.asarray(rows, dtype=np.int64)] = values
    return series


def detector_flags(model, model_type, history, params, x, batch) -> np.ndarray:
    """The detector's decision on every row of ``x`` (theta and window of the .json)."""
    adapter = ModelAdapter(predictor=model, keras_model=model, source_description="attribution")
    from adversarial.targets import valid_target_bounds
    first, last = valid_target_bounds(model_type, len(x), history, 0)
    idx = np.arange(first, last, dtype=np.int64)
    errors = model_errors_numpy(adapter, x, model_type, idx, history if history is not None else 0, 0, batch)
    scores = instance_detection_scores(errors, "max_mse" if params.get("instance_score") == "max" else "mean_mse")
    flagged = np.zeros(len(x), dtype=bool)
    flagged[idx] = repo_cached_detect(scores, float(params["best_theta"]), int(params["best_window"]),
                                      model_type, "same")
    return flagged


def select_attacks(args, n_rows):
    tab = attack_table.table(args.dataset)
    if args.part != "all":
        start, end = splits.bounds(args.dataset, n_rows).part(args.part)
        tab = [a for a in tab if start <= a.start < end]
    if args.attacks:
        wanted = set(args.attacks)
        unknown = wanted - {a.id for a in attack_table.table(args.dataset)}
        if unknown:
            raise SystemExit(f"unknown attack numbers {sorted(unknown)}")
        tab = [a for a in tab if a.id in wanted]
    return tab


def main(argv=None) -> int:
    args = parse_args(argv)
    from purification.common import git_state, load_data, load_detector
    model, model_type, history, params, name = load_detector(args.model_dir, allow_baseline=True)
    if hasattr(model, "feature_scores"):  # IPAL baselines are not differentiable
        gradient = [m for m in args.methods if m in ("SM", "SG", "IG", "EG", "SHAP")]
        if args.methods == ["MSE", "SM", "SG", "IG", "EG", "LEMNA"]:  # the default
            args.methods = ["MSE", "LEMNA"]
        elif gradient:
            raise SystemExit(f"{model_type} is not differentiable: {gradient} need a neural detector "
                             "(MSE, LEMNA and LEMNA-FUNG apply)")
    if args.ensemble is None:
        args.ensemble = [m for m in ("MSE", "SM", "LEMNA") if m in args.methods]
        if len(args.ensemble) < 2:
            args.ensemble = []
    missing = [m for m in args.ensemble if m not in args.methods]
    if missing:
        raise SystemExit(f"--ensemble {missing} not in --methods")
    if not attack_table.has_table(args.dataset):
        raise SystemExit(f"{args.dataset}: attribution needs the attacked features (attack_table.py)")
    started = time.time()
    x_train, x_test, y_test, cols = load_data(args.dataset)
    problems = attack_table.check(args.dataset, infer_attack_labels(args.dataset, y_test))
    if problems:
        raise SystemExit(f"the attack table does not match the labels of {args.dataset}: {problems[:3]}")
    x = load_series(args.series, x_test, cols) if args.series else x_test
    series_name = Path(args.series).stem if args.series else "clean"
    if args.series:
        series_name = Path(args.series).parent.name + "_" + series_name
    out = Path(args.out or Path("outputs/attribution") / Path(args.model_dir).name / args.dataset.replace(":", "_")
               / series_name)
    out.mkdir(parents=True, exist_ok=True)

    explainer = DetectorExplainer(model, model_type, history, batch=args.batch, seed=args.seed)
    if any(m in args.methods for m in ("IG", "EG", "SHAP")):
        windows = benign_windows(explainer, x_train)
        explainer.baseline = windows.mean(axis=0)
        explainer.background = background_subset(windows)
    flagged = detector_flags(model, model_type, history, params, x, args.batch) if "real" in args.timing else None
    actuators = set(actuator_indices(cols))
    attacks = select_attacks(args, len(x))
    print(f"{name}: {model_type}, input window {explainer.length} rows; {len(attacks)} attacks, "
          f"methods {' '.join(args.methods)}, timing {' '.join(args.timing)}, series {series_name}", flush=True)

    no_truth = [a.id for a in attacks if not a.manipulated]
    if no_truth:  # e.g. HAI attacks on points that are not recorded: nothing to rank
        print(f"attacks without a recorded manipulated feature, not explained: {no_truth}")
        attacks = [a for a in attacks if a.manipulated]
    rank_rows, missed = [], {t: [] for t in args.timing}
    for timing in args.timing:
        saved = {}
        for a in attacks:
            detect = None
            if timing == "real":
                detect = first_detection(flagged, a.start, a.end)
                if detect is None:
                    missed[timing].append(a.id)
                    print(f"  [{timing}] attack {a.id}: missed by the detector", flush=True)
                    continue
            rows = sample_rows(a.start, a.end, explainer.first_row, args.samples, detect)
            if len(rows) == 0:
                continue
            t0 = time.time()
            heavy = [m for m in args.methods if m == "LEMNA"]
            attributions = explain_rows(explainer, x, rows, [m for m in args.methods if m not in heavy])
            if heavy:
                few = rows[:args.lemna_rows] if args.lemna_rows > 0 else rows
                attributions.update(explain_rows(explainer, x, few, heavy))
            attributions = {m: attributions[m] for m in args.methods}
            scores = {m: aggregate(v) for m, v in attributions.items()}
            if args.ensemble:  # over the rows every method explained (LEMNA may explain fewer)
                common = min(len(scores[m]) for m in args.ensemble)
                scores["ensemble"] = ensemble([scores[m][:common] for m in args.ensemble])
            saved[f"rows/{a.id}"] = rows
            for m, v in scores.items():
                saved[f"{m}/{a.id}"] = v.astype(np.float32)
            if args.save_full:
                for m, v in attributions.items():
                    if v.ndim == 3:
                        saved[f"full_{m}/{a.id}"] = v.astype(np.float32)
            this_attack = []
            for f in a.manipulated:
                if f not in cols:
                    print(f"  [{timing}] attack {a.id}: {f} is not a feature of {args.dataset}, skipped")
                    continue
                k = cols.index(f)
                m_info = next(m for m in a.manipulations if m["feature"] == f)
                for method, v in scores.items():
                    this_attack.append(dict(
                        timing=timing, attack=a.id, doc="+".join(map(str, a.doc)), feature=f,
                        pattern=m_info["pattern"], magnitude=m_info["magnitude"], multi=len(a.manipulated) > 1,
                        feature_type="actuator" if k in actuators else "sensor", attack_rows=a.length,
                        first_row=int(rows[0]), delay=int(rows[0] - a.start), samples=len(v), method=method,
                        n_features=len(cols), **timing_ranks(v, k)))
            rank_rows += this_attack
            ranks = {m: [r["rank_first"] for r in this_attack if r["method"] == m] for m in scores}
            print(f"  [{timing}] attack {a.id} ({a.length} rows, {len(rows)} explained from row {rows[0]}), "
                  f"rank of {'/'.join(a.manipulated)}: "
                  + " ".join(f"{m}={'/'.join(map(str, r))}" for m, r in ranks.items() if r)
                  + f"  [{time.time() - t0:.0f}s]", flush=True)
        np.savez_compressed(out / f"scores_{timing}.npz", features=np.array(cols), **saved)

    write_csv(out / "ranks.csv", rank_rows)
    summary = summarise(rank_rows)
    write_csv(out / "summary.csv", summary)
    config = dict(vars(args), model=name, model_type=model_type, history=history,
                  theta=params.get("best_theta"), window=params.get("best_window"), series_name=series_name,
                  input_window=explainer.length, missed=missed, n_attacks=len(attacks), no_ground_truth=no_truth,
                  runtime_seconds=time.time() - started, git=git_state())
    with open(out / "config.json", "w") as fd:
        json.dump(config, fd, indent=1, default=str)
    for row in summary:
        print(f"{row['timing']:>5} {row['method']:<9} mean rank first {row['rank_first']:.2f} "
              f"tavg {row['rank_tavg']:.2f} | ranked first {row['top1']:.2f}, top 5 {row['top5']:.2f} "
              f"({row['pairs']} attack-feature pairs)")
    print(f"wrote {out}")
    return 0


def summarise(rank_rows):
    out = []
    for timing in sorted({r["timing"] for r in rank_rows}):
        for method in dict.fromkeys(r["method"] for r in rank_rows):
            sel = [r for r in rank_rows if r["timing"] == timing and r["method"] == method]
            if not sel:
                continue
            row = dict(timing=timing, method=method, pairs=len(sel), attacks=len({r["attack"] for r in sel}))
            row.update({k: float(np.mean([r[k] for r in sel])) for k in RANK_KEYS})
            row["top1"] = float(np.mean([r["rank_first"] == 1 for r in sel]))
            row["top5"] = float(np.mean([r["rank_first"] <= 5 for r in sel]))
            out.append(row)
    return out


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    sys.exit(main())
