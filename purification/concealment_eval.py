"""Purification against the concealment attacks of Erba et al. (realistic threat model).

Threat model (Erba et al. ACSAC 2020, ACSAC 2022, DIMVA 2023; Erba et al. RICSS 2024):
the attacker sits between the PLCs and the SCADA / detector and rewrites, in real time,
the readings of the PLCs it controls. It can change only the reading being sent now:
readings already received are in the historian ("the attacker alters the past" is not
realisable) and future readings are unknown ("the attacker knows the future" is not
realisable). There is no small magnitude budget: a reading can take any value in the
normal operating range (the training range here; discrete states stay valid).

Controlled features (--controlled), per attack: the features of the SWaT stage(s) of
its target components (an attacker in the PLCs that run the attacked process stage,
the topology-based setting of Erba et al. 2020):
  stage-all      sensors and actuator states of those stages (default)
  stage-sensors  only their sensors (the actuators keep their real state)
  all-sensors / all   every sensor / every feature (unconstrained)

Attacks:
  replay       (black box) the controlled readings are replaced by those recorded before
               the attack: as many rows as the attack lasts, ending --guard rows before
               it and starting --guard rows after the previous attack (capture then
               replay, Erba et al.; capture_window)                    -> `conceal`
  autoencoder  (black box) an autoencoder trained on benign data maps each anomalous
               reading to a normal-looking one; the controlled features are replaced
               (Erba et al. 2020, learning-based, partially constrained) -> `conceal`
  whitebox     (Erba & Tippenhauer, DIMVA 2023) online: for each attack reading in
               time order, with the past fixed to what was already sent, the controlled
               continuous features of the CURRENT reading only (sensor values; actuator
               states stay as observed, as in their attack) are moved by sign steps of
               the detector score's gradient (a step is kept only if the score falls,
               otherwise it is halved)
               until the reading is no longer anomalous ("minimal", their NTP / NA
               setting) or for a fixed number of steps ("full", their baseline that moves
               every attack reading as far as it can). Target: the UNDEFENDED detector
               (the attacker does not know the purifier; transfer) or the DEFENDED one
               (it knows the purifier and differentiates through it, EOT over its
               randomness). A purifier with look-ahead d also reads the d rows after the
               current one; the attacker does not know them and assumes the current
               reading persists.

Evaluation (`evaluate`): the defended detector (purifier + recalibrated theta and window,
variant A / B as recorded in the defense file) on the final split, on one central
block of --block-length rows of every attack (as phase 2) and optionally on the whole
attacks, without attack and after it, over fresh purification draws.
"""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import tensorflow as tf

import attack_table
from adversarial.detector import repo_cached_detect
from adversarial.targets import actuator_indices, infer_attack_labels
from evaluation import evaluate_part, summary as ipal_summary
from .attack import DefendedDetector, central_blocks, raw_observation, reproduction_ok
from .calibration import build_splits
from .common import git_state, load_data, load_detector, load_purifier, purifier_for_defense
from .instances import Scorer, errors_tf, make_geometry, window_index
from .purifier import Purifier, seed_pair

# SWaT attacks: documentation number, first row and end (exclusive) in the test file,
# target components (attack_table.py, data/SWAT/attacks.json: the labels of
# data/SWAT/process_SWaT.py and the targets of Fung et al.)
SWAT_ATTACKS = [(a.id, a.start, a.end, "/".join(a.targets)) for a in attack_table.table("SWAT")]
CONTROLLED_MODES = ("stage-all", "stage-sensors", "all-sensors", "all")


def stage_of(name: str) -> Optional[int]:
    """SWaT process stage of a component (FIT101 -> 1, AIT504 -> 5); None if unknown."""
    m = re.search(r"(\d)\d\d", str(name))
    return int(m.group(1)) if m else None


def attack_runs(labels, offset: int, table=None) -> List[dict]:
    """Contiguous attack runs of a split chunk (local indices; labels start at row 0 of the
    chunk, which is row `offset` of the test file), with their documentation number and
    target stages when the run matches the SWaT table."""
    idx = np.flatnonzero(np.asarray(labels).astype(int) == 1)
    if len(idx) == 0:
        return []
    by_start = {start: (doc, end, targets) for doc, start, end, targets in (SWAT_ATTACKS if table is None else table)}
    runs = []
    for r in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1):
        s, e = int(r[0]), int(r[-1]) + 1
        doc, end, targets = by_start.get(offset + s, (None, None, None))
        if doc is not None and end != offset + e:
            doc = targets = None
        stages = sorted({stage_of(t) for t in re.split(r"[/,]", targets) if stage_of(t)}) if targets else None
        runs.append(dict(start=s, end=e, doc=doc, targets=targets, stages=stages))
    return runs


def controlled_mask(run: dict, cols, mode: str) -> np.ndarray:
    cols = [str(c) for c in cols]
    act = np.zeros(len(cols), bool)
    act[actuator_indices(cols)] = True
    if mode == "all":
        return np.ones(len(cols), bool)
    if mode == "all-sensors":
        return ~act
    if mode not in CONTROLLED_MODES:
        raise ValueError(f"unknown controlled mode {mode!r}")
    if not run.get("stages"):
        raise SystemExit(f"attack run at {run['start']}: target stages unknown (not a SWaT attack); "
                         "use --controlled all or all-sensors")
    in_stage = np.array([stage_of(c) in run["stages"] for c in cols])
    return in_stage & ~act if mode == "stage-sensors" else in_stage


def final_chunk(dataset, x_train, x_test, y_test):
    splits = build_splits(dataset, x_train, x_test, y_test, make_geometry("AE", None, 0, 1, 0))
    return splits.final_offset, splits.final_len, np.asarray(y_test)[splits.final_offset:splits.final_offset + splits.final_len]


def discrete_values(x_train: np.ndarray, max_unique: int = 10) -> dict:
    """Feature -> sorted allowed values, for features with few distinct training values."""
    out = {}
    for j in range(x_train.shape[1]):
        u = np.unique(x_train[:, j])
        if len(u) <= max_unique:
            out[j] = u
    return out


def capture_window(attack_mask, start: int, need: int, guard: int):
    """Rows [a, b) the replay attacker records before the attack starting at row `start`:
    `need` consecutive normal rows, at least `guard` rows away from any attack (before
    and after), taken from the most recent normal stretch that has room for them; if no
    stretch does, the whole usable part of the longest one (the replay is then cyclic).
    attack_mask covers the whole test file, so attacks before the evaluated split count."""
    normal = ~np.asarray(attack_mask[:start], dtype=bool)
    idx = np.flatnonzero(normal)
    if len(idx) == 0:
        raise SystemExit(f"attack at row {start}: no normal row before it")
    best = None
    for run in reversed(np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)):
        lo = int(run[0]) + (guard if run[0] > 0 else 0)   # the file's first row follows no attack
        hi = int(run[-1]) + 1 - guard                     # every stretch here ends at an attack
        if hi - lo >= need:
            return hi - need, hi
        if hi - lo > 0 and (best is None or hi - lo > best[1] - best[0]):
            best = (lo, hi)
    if best is None:
        raise SystemExit(f"attack at row {start}: no normal stretch longer than twice --guard {guard} before it")
    return best


# ---------------------------------------------------------------------- conceal (black box)
def add_conceal_args(ap):
    ap.add_argument("--dataset", default="SWAT-CLEAN")
    ap.add_argument("--attack", choices=["replay", "autoencoder"], required=True)
    ap.add_argument("--controlled", choices=CONTROLLED_MODES, default="stage-all")
    ap.add_argument("--capture", type=int, default=0,
                    help="replay: rows recorded before each attack; 0 (default) = as many as the attack "
                         "lasts, replayed once (Erba et al.'s replay); N > 0 = at most N rows, replayed "
                         "cyclically")
    ap.add_argument("--guard", type=int, default=200,
                    help="replay: normal rows left between an attack and the recording, on both sides "
                         "(the recording ends this many rows before the attack, as in Erba et al.'s code, "
                         "and starts this many rows after the previous attack, whose labelled end is "
                         "followed by the plant's recovery)")
    ap.add_argument("--attacker-rows", type=int, default=0,
                    help="autoencoder: benign training rows the attacker eavesdropped (0 = all)")
    ap.add_argument("--ae-epochs", type=int, default=100)
    ap.add_argument("--ae-layers", type=int, default=4)
    ap.add_argument("--ae-compression", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)


def run_conceal(args) -> int:
    from concealment.autoencoder_attack import AutoencoderConfig, BlackBoxAutoencoderAttack
    from concealment.postprocess import DomainConstraints
    from concealment.replay import ReplayAttack
    out = Path(args.out)
    if (out / "concealed.npz").exists():
        raise SystemExit(f"{out}/concealed.npz exists; use a new --out")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    x_train, x_test, y_test, cols = load_data(args.dataset)
    off, n, labels = final_chunk(args.dataset, x_train, x_test, y_test)
    runs = attack_runs(labels, off)
    domain = DomainConstraints.from_training(x_train)
    ae = None
    if args.attack == "autoencoder":
        rows = x_train if not args.attacker_rows else x_train[:args.attacker_rows]
        cfg = AutoencoderConfig(layers=args.ae_layers, compression=args.ae_compression, epochs=args.ae_epochs,
                                seed=args.seed, verbose=0)
        ae = BlackBoxAutoencoderAttack("partially_constrained", config=cfg).fit(rows)
        print(f"attacker autoencoder: {len(rows)} benign rows, {ae.epochs_run} epochs, {ae.train_time_s:.0f}s", flush=True)
    all_rows, all_adv, info = [], [], []
    attack_mask = np.asarray(y_test).astype(int) == 1
    for r in runs:
        s, e = off + r["start"], off + r["end"]
        mask = controlled_mask(r, cols, args.controlled)
        x_anom = x_test[s:e]
        if args.attack == "replay":
            need = (e - s) if args.capture <= 0 else min(args.capture, e - s)
            a, b = capture_window(attack_mask, s, need, args.guard)
            res = ReplayAttack("cyclic").fit(x_test[a:b]).transform(x_anom, feature_mask=mask)
            extra = dict(capture_start=int(a), capture_rows=int(b - a), capture_gap=int(s - b),
                         wraps=bool(b - a < e - s))
        else:
            res = ae.transform(x_anom, feature_mask=mask)
            extra = {}
        x_adv = domain.apply(res.adversarial, x_anom, mask)
        all_rows.append(np.arange(s, e))
        all_adv.append(x_adv)
        changed = np.abs(x_adv - x_anom) > 1e-9
        info.append(dict(doc=r["doc"], targets=r["targets"], stages=r["stages"], start=int(s), end=int(e),
                         controlled=[str(cols[j]) for j in np.flatnonzero(mask)],
                         changed_cells=int(changed.sum()), **extra))
    np.savez_compressed(out / "concealed.npz", rows=np.concatenate(all_rows), x_adv=np.concatenate(all_adv),
                        feature_names=np.array(cols))
    meta = dict(attack=args.attack, controlled=args.controlled, dataset=args.dataset, final_offset=int(off),
                runs=info, settings={k: v for k, v in vars(args).items() if k not in ("out",)},
                runtime_seconds=time.time() - started, git=git_state())
    with open(out / "concealed.json", "w") as fd:
        json.dump(meta, fd, indent=1, default=str)
    print(f"concealed {len(runs)} attacks ({sum(len(r) for r in all_rows)} rows) with {args.attack}, "
          f"controlled={args.controlled}", flush=True)
    return 0


# ---------------------------------------------------------------------- white box (DIMVA 2023)
class _TargetScore:
    """Instance score of the attacker's target detector at the current reading, with
    the reading as a free variable: windows (n, Lw, d) with the current row (and the
    look-ahead rows, assumed equal to it) replaced by v (n, d)."""

    def __init__(self, model, purifier, geom, raw_obs: bool, batch: int):
        self.purifier = purifier
        self.batch = int(batch)
        rows = np.zeros((geom.length, 1), np.float32)
        rows[geom.target_pos:] = 1.0
        rmask = tf.constant(rows[None])

        @tf.function
        def score_grad(base, v, seed):
            with tf.GradientTape() as tape:
                tape.watch(v)
                w = base * (1.0 - rmask) + rmask * v[:, None, :]
                s = tf.reduce_mean(errors_tf(model, purifier, w, geom, seed, "full", raw_observed=raw_obs), axis=1)
                total = tf.reduce_sum(s)
            return s, tape.gradient(total, v)

        self._fn = score_grad

    def __call__(self, base: np.ndarray, v: np.ndarray, seeds) -> tuple:
        n = len(v)
        pad = self.batch - n
        b = np.concatenate([base, np.repeat(base[-1:], pad, 0)]) if pad else base
        vv = np.concatenate([v, np.repeat(v[-1:], pad, 0)]) if pad else v
        s_sum, g_sum = 0.0, 0.0
        for sd in seeds:
            s, g = self._fn(tf.constant(b, tf.float32), tf.constant(vv, tf.float32), sd)
            s_sum = s_sum + s.numpy()[:n]
            g_sum = g_sum + g.numpy()[:n]
        return s_sum / len(seeds), g_sum / len(seeds)


def whitebox_conceal(x_test, segments, masks, target: _TargetScore, geom, theta, args, lower, upper,
                     allowed, feat_range, stochastic: bool):
    """Online concealment, reading by reading (all attacks in parallel). segments: list of
    (first, last + 1) global rows; masks: (n_runs, d) controlled features."""
    x_att = x_test.copy()
    n_runs = len(segments)
    # the white-box attack moves continuous readings only (Erba & Tippenhauer 2023 spoof
    # sensor values); discrete states (actuators) stay as observed -- the black-box
    # attacks are the ones that spoof them
    continuous = np.ones(x_test.shape[1], bool)
    continuous[list(allowed)] = False
    margin = args.wb_margin if args.wb_margin is not None else (0.1 if stochastic else 0.0)
    goal = theta * (1.0 - margin)
    eot = max(1, args.eot) if stochastic else 1
    stats = [dict(rows=0, modified=0, below=0, iterations=0, max_change=0.0) for _ in range(n_runs)]
    longest = max(e - s for s, e in segments)
    for k in range(longest):
        act = [r for r in range(n_runs) if segments[r][0] + k < segments[r][1]]
        rows = np.array([segments[r][0] + k for r in act])
        base = x_att[window_index(rows, geom, len(x_att))].astype(np.float32)
        m = (masks[act] & continuous[None, :]).astype(np.float32)
        v0 = x_att[rows].astype(np.float32)
        v = v0.copy()
        step = np.repeat((args.wb_step * feat_range)[None, :], len(act), 0).astype(np.float32)
        seeds = [seed_pair(77, args.seed, k, 0, e) for e in range(eot)]
        s, g = target(base, v, seeds)
        best_s, best_v = s.copy(), v.copy()
        active = np.ones(len(act), bool) if args.wb_mode == "full" else s >= goal
        active &= m.any(axis=1)          # an attack whose stages have no controlled feature
        it = 0
        while active.any() and it < args.wb_iters:
            it += 1
            cand = v - step * np.sign(g) * m * active[:, None]
            cand = np.where(m > 0, np.clip(cand, lower, upper), cand)   # only the readings it sends
            seeds = [seed_pair(77, args.seed, k, it, e) for e in range(eot)]
            if stochastic:
                # common random numbers: the current reading is scored again under the
                # draws used for the candidate. Comparing the candidate with an estimate
                # kept from earlier draws rejects real improvements whenever that estimate
                # was low by chance (each rejection halves the step), and stops the row on
                # one lucky estimate below the goal
                s, g = target(base, v, seeds)
            s_new, g_new = target(base, cand, seeds)
            # monotone descent: a step is kept only if the score falls, otherwise it is halved
            # (Erba & Tippenhauer stop iterating once the error no longer decreases)
            imp = active & (s_new < s)
            v[imp], s[imp], g[imp] = cand[imp], s_new[imp], g_new[imp]
            step[active & ~imp] *= 0.5
            best_s, best_v = s.copy(), v.copy()
            small = (step * m).max(axis=1) < args.wb_min_step * (feat_range * m).max(axis=1).clip(min=1e-12)
            active &= ~small
            if args.wb_mode == "minimal":
                active &= best_s >= goal
        final = best_v
        # write back only the controlled features (the others stay exactly as observed;
        # the optimisation runs in float32)
        moved = (m > 0) & (np.abs(final - v0) > 0)
        x_att[rows] = np.where(moved, final.astype(np.float64), x_att[rows])
        for i, r in enumerate(act):
            st = stats[r]
            st["rows"] += 1
            changed = np.abs(final[i] - v0[i]) > 1e-7
            st["modified"] += int(changed.any())
            st["below"] += int(best_s[i] < theta)
            st["iterations"] += it
            st["max_change"] = max(st["max_change"], float((np.abs(final[i] - v0[i]) / np.maximum(feat_range, 1e-12)).max()))
    return x_att, stats


# ---------------------------------------------------------------------- evaluation
def add_evaluate_args(ap):
    ap.add_argument("--defense", required=True, help="defense_*.json written by calibrate (level 0 = no defense)")
    ap.add_argument("--concealed", nargs="*", default=[], metavar="NPZ",
                    help="concealed.npz files written by `conceal` (black-box attacks) to evaluate")
    ap.add_argument("--whitebox", nargs="*", default=[], choices=["undefended", "defended"],
                    help="white-box attacks to run: against the undefended detector (the attacker does not "
                         "know the purifier) and / or the defended one (it does)")
    ap.add_argument("--controlled", choices=CONTROLLED_MODES, default="stage-all", help="whitebox: controlled features")
    ap.add_argument("--wb-mode", choices=["minimal", "full"], default="minimal")
    ap.add_argument("--wb-iters", type=int, default=50)
    ap.add_argument("--wb-step", type=float, default=0.05, help="whitebox: first step, fraction of the training range")
    ap.add_argument("--wb-min-step", type=float, default=1e-3)
    ap.add_argument("--wb-margin", type=float, default=None,
                    help="whitebox minimal: stop at score < theta (1 - margin); default 0, or 0.1 against a "
                         "stochastic target")
    ap.add_argument("--eot", type=int, default=5, help="whitebox against a stochastic target: draws per step")
    ap.add_argument("--block-length", type=int, default=64)
    ap.add_argument("--whole-runs", action="store_true", help="also evaluate every whole attack of at most --max-run rows")
    ap.add_argument("--max-run", type=int, default=10000)
    ap.add_argument("--eval-draws", type=int, default=10)
    ap.add_argument("--full-final", action="store_true",
                    help="also decide on EVERY row of the final split (as calibrate does) and compute the IPAL "
                         "metrics (evaluation/: attacks detected, time to detection, separate false alarms, "
                         "eTaPR, ...) of each series; as costly as one calibration per series and draw")
    ap.add_argument("--require-reproduction", default=None, metavar="CALIBRATION_JSON")


def defense_purifier(dfn, cols, x_train):
    if dfn.get("purifier_kind", "diffpure") == "diffpure":
        keep = actuator_indices(cols) if dfn.get("keep_actuators") else None
        return load_purifier(dfn.get("diffusion"), int(dfn["t_star"]), int(dfn["steps"]), dfn["sampler"], keep)[0]
    return purifier_for_defense(dfn, cols, x_train)


def run_evaluate(args) -> int:
    """Clean detection, then every requested attack, on one defense."""
    started = time.time()
    if args.require_reproduction:
        ok, msg = reproduction_ok(args.require_reproduction, args.model_dir)
        print(msg, flush=True)
        if not ok:
            return 3
    out = Path(args.out)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    out.mkdir(parents=True, exist_ok=True)
    with open(args.defense) as fd:
        dfn = json.load(fd)
    if dfn["model_dir"] != args.model_dir:
        raise SystemExit(f"{args.defense}: defense of {dfn['model_dir']}, not of {args.model_dir}")
    concealed = []
    for path in args.concealed:
        with open(Path(path).with_suffix(".json")) as fd:
            meta = json.load(fd)
        concealed.append((f"{meta['attack']}_{meta['controlled']}", path, meta))
    model, model_type, history, params, name = load_detector(args.model_dir)
    geom = make_geometry(model_type, history, int(dfn["target_offset"]), int(dfn["context"]), int(dfn.get("lookahead", 0)))
    x_train, x_test, y_test, cols = load_data(args.dataset)
    splits = build_splits(args.dataset, x_train, x_test, y_test, geom)
    off, n, labels = splits.final_offset, splits.final_len, splits.final_labels
    first = geom.first_target
    purifier = defense_purifier(dfn, cols, x_train)
    raw = raw_observation(dfn)
    draws = args.eval_draws if purifier.stochastic else 1
    scorer = Scorer(model, purifier, geom, args.batch, raw_observed=raw)
    det = DefendedDetector(scorer, dfn["theta"], dfn["window"], model_type, off, n, first)
    full_labels = np.zeros(n, int)
    full_labels[first:] = np.asarray(labels).astype(int)
    runs = attack_runs(full_labels, off)
    attack_local = np.flatnonzero(full_labels == 1)
    attack_local = attack_local[attack_local >= first]
    targets = central_blocks(attack_local, args.block_length)
    near = det.near(targets)
    run_of_target = np.searchsorted([r["start"] for r in runs], targets, side="right") - 1
    whole = [r for r in runs if r["end"] - r["start"] <= args.max_run] if args.whole_runs else []
    rows_w = np.concatenate([np.arange(max(r["start"], first), r["end"]) for r in whole]) if whole else None
    near_w = det.near(rows_w) if whole else None
    full_rows = np.arange(first, n) if args.full_final else None
    attack_ids = (attack_table.row_ids(args.dataset, infer_attack_labels(args.dataset, y_test), strict=False)
                  if args.full_final else None)
    print(f"{name} | defense {dfn.get('purifier_kind', 'diffpure')} level {dfn.get('level', dfn['t_star'])} "
          f"observed={'raw' if raw else 'purified'} keep_actuators={bool(dfn.get('keep_actuators'))} "
          f"theta={det.theta:.6g} w={det.window} | {len(runs)} attacks, {len(targets)} block rows, "
          f"{draws} draws", flush=True)

    def evaluate(series, seed0):
        res = dict(blocks=np.stack([det.decide(series, targets, near, seed0 + 1000 * d) for d in range(draws)]))
        if whole:
            res["whole"] = np.stack([det.decide(series, rows_w, near_w, seed0 + 500 + 1000 * d) for d in range(draws)])
        if full_rows is not None:
            res["ipal"] = []
            for d in range(draws):
                dec = det.decide(series, full_rows, full_rows, seed0 + 700 + 1000 * d, full=True)
                flagged = np.zeros(len(series), dtype=bool)
                flagged[off + full_rows] = dec
                m, _, _ = evaluate_part(flagged, attack_ids, args.dataset, "final", off + first, off + n)
                res["ipal"].append(ipal_summary(m))
        return res

    def per_run_rows(tag, res, stats=None):
        rows = []
        for i, r in enumerate(runs):
            sel = run_of_target == i
            fl = res["blocks"][:, sel]
            row = dict(attack=tag, doc=r["doc"], targets=r["targets"], stages=r["stages"], start=int(off + r["start"]),
                       rows=int(r["end"] - r["start"]), block_rows=int(sel.sum()), flagged=float(fl.mean()),
                       detected=float(fl.any(axis=1).mean()))
            if whole and r in whole:
                selw = (rows_w >= r["start"]) & (rows_w < r["end"])
                row.update(whole_flagged=float(res["whole"][:, selw].mean()),
                           whole_detected=float(res["whole"][:, selw].any(axis=1).mean()))
            if stats is not None:
                row.update({f"wb_{k}": v for k, v in stats[i].items()})
            rows.append(row)
        return rows

    def headline(res, rows):
        out = dict(flagged=float(res["blocks"].mean()), flagged_std=float(res["blocks"].mean(axis=1).std()),
                   attacks_detected=float(np.mean([p["detected"] for p in rows])))
        if "ipal" in res:  # mean and std over the draws of every IPAL summary metric
            for key in res["ipal"][0]:
                values = [r[key] for r in res["ipal"] if r.get(key) is not None and np.isfinite(r[key])]
                out[f"ipal_{key}"] = float(np.mean(values)) if values else None
                out[f"ipal_{key}_std"] = float(np.std(values)) if values else None
        return out

    clean = evaluate(x_test, 50_000_000)
    per_run = per_run_rows("none", clean)
    results = dict(none=dict(headline(clean, per_run), settings=dict(attack="none")))
    print(f"  none: block rows flagged {results['none']['flagged']:.4f}, attacks detected "
          f"{results['none']['attacks_detected']:.3f}", flush=True)
    for k, (tag, path, meta) in enumerate(concealed):
        with np.load(path) as z:
            rows, x_adv, names = z["rows"], z["x_adv"], [str(c) for c in z["feature_names"]]
        if names != [str(c) for c in cols]:
            raise SystemExit(f"{path}: different features")
        x_att = x_test.copy()
        x_att[rows] = x_adv
        res = evaluate(x_att, 60_000_000 + 10_000 * k)
        pr = per_run_rows(tag, res)
        per_run += pr
        results[tag] = dict(headline(res, pr), settings={**meta.get("settings", {}), "kind": "concealed", "file": path})
        print(f"  {tag}: block rows flagged {results[tag]['flagged']:.4f}, attacks detected "
              f"{results[tag]['attacks_detected']:.3f}", flush=True)
    if args.whitebox:
        pre = geom.length + 2 * int(dfn["window"]) + 2
        blocks = [targets[run_of_target == i] for i in range(len(runs))]
        # rows the attacker conceals: from `pre` rows before the block (so every score a
        # block decision reads is computed on concealed rows) to its end; a run that is
        # also evaluated whole (--whole-runs) is concealed from its first to its last row
        segments = [((off + r["start"], off + r["end"]) if r in whole else
                     (off + max(r["start"], int(b[0]) - pre), off + int(b[-1]) + 1)) for r, b in zip(runs, blocks)]
        masks = np.stack([controlled_mask(r, cols, args.controlled) for r in runs])
        feat_range = (x_train.max(0) - x_train.min(0)).astype(np.float32)
        allowed = discrete_values(x_train)
    for k, tgt in enumerate(args.whitebox):
        if tgt == "defended":
            t_pur, t_raw, t_theta = purifier, raw, float(dfn["theta"])
        else:
            t_pur, t_raw, t_theta = Purifier(None, 0, 0), False, float(params["best_theta"])
        t0 = time.time()
        target = _TargetScore(model, t_pur, geom, t_raw, batch=len(runs))
        x_att, stats = whitebox_conceal(x_test, segments, masks, target, geom, t_theta, args,
                                        x_train.min(0).astype(np.float32), x_train.max(0).astype(np.float32),
                                        allowed, feat_range, t_pur.stochastic)
        tag = f"whitebox_{tgt}_{args.controlled}"
        changed = np.flatnonzero(np.any(np.abs(x_att - x_test) > 0, axis=1))
        np.savez_compressed(out / f"{tag}_rows.npz", rows=changed, x_adv=x_att[changed], feature_names=np.array(cols))
        res = evaluate(x_att, 70_000_000 + 10_000 * k)
        pr = per_run_rows(tag, res, stats)
        per_run += pr
        results[tag] = dict(headline(res, pr), settings=dict(
            attack="whitebox", target=tgt, controlled=args.controlled, mode=args.wb_mode, iters=args.wb_iters,
            step=args.wb_step, min_step=args.wb_min_step, margin=args.wb_margin, eot=args.eot, target_theta=t_theta,
            segments=segments, seconds=time.time() - t0))
        print(f"  {tag}: block rows flagged {results[tag]['flagged']:.4f}, attacks detected "
              f"{results[tag]['attacks_detected']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    summary = dict(model=name, model_dir=args.model_dir, defense=dict(dfn, purifier=purifier.describe()),
                   eval_draws=draws, block_length=args.block_length, n_attacks=len(runs), n_block_rows=int(len(targets)),
                   whole_runs=bool(whole), attacks=results, runtime_seconds=time.time() - started, git=git_state())
    with open(out / "summary.json", "w") as fd:
        json.dump(summary, fd, indent=1, default=float)
    with open(out / "per_run.csv", "w", newline="") as fd:
        keys = []
        for p in per_run:
            keys += [k for k in p if k not in keys]
        w = csv.DictWriter(fd, fieldnames=keys)
        w.writeheader()
        w.writerows(per_run)
    print(f"RESULT {name}: " + "; ".join(f"{k} {v['flagged']:.3f}" for k, v in results.items())
          + f" [{time.time() - started:.0f}s]", flush=True)
    return 0
