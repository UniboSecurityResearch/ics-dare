#!/usr/bin/env python3
"""Attribution of a detector's alarms to the manipulated features (attribution/README.md).

For every attack of the test file (attack_table.py: the documented attacks and the
features each one manipulates) and every method (attribution/explain.py), explains
--samples consecutive scored rows from each --timing (attribution/protocol.py, Fung et
al., "Attributions for ML-based ICS anomaly detection: from theory to practice", NDSS
2024, Sec. IV-B):

  early       from the attack start (the input window ends where the attack begins)
  best-guess  from where the input window starts at the attack start
  practical   from the detector's first alarm in the attack (--detection: the model's
              theta and window, or Fung et al.'s 99.95th percentile of the validation
              scores); practical+25: 25 rows later

and ranks every manipulated feature among all features (attribution/ranking.py), with the
properties Fung et al. break the results down by (feature type, magnitude, single or
multi-point, attribution/properties.py) and the stage of the feature. The protocol and its
sources: attribution/EVALUATION.md.

    python3 main_attribution.py --model-dir models/swatchrono_cnn_s7
    python3 main_attribution.py --model-dir models/swatchrono_cnn_s7 --methods MSE SM --attacks 1 8 28
    # the checks of the attributions against the detector (slower):
    python3 main_attribution.py --model-dir models/swatchrono_cnn_s7 --deletion 10 --randomization
    # the same attacks under an adversarial attack or a concealment (attribution under attack):
    python3 main_attribution.py --model-dir models/swatchrono_cnn_s7 \\
        --series outputs/adversarial/<run>/<attack>/evasion/changed_rows.npz

    # the TEP manipulations of Fung et al., one at a time (slurm/tep_manipulations.sbatch runs all):
    python3 main_attribution.py --model-dir models/tep_cnn_s7 --dataset TEP:line_p5s_s7
    # a cross-fitted supervised detector (main_train_classifier.py): the folder of its folds;
    # each run is explained with the fold that did not see attacks on its feature
    python3 main_attribution.py --model-dir models/tep_bilstm_shats --dataset TEP:line_p5s_s7

Outputs (--out, default outputs/attribution/<model folder>/<dataset>/<clean | series name>;
python3 -m tools.attribution_report merges the runs into Fung et al.'s tables):
  ranks.csv           one row per (timing, attack, manipulated feature, method)
  summary.csv         per (timing, method): AvgRank, mean ranks, share ranked first / top 5 / top 10
  deletion.csv        --deletion: per (timing, attack, method) the deletion check
  randomization.csv   --randomization: per (timing, attack, method) the rank correlation
                      with the attributions of the re-initialised detector
  scores_<timing>.npz per attack and method the per-feature scores of the explained rows
                      ("<method>/<attack id>", (N, d)) and the rows ("rows/<attack id>")
  config.json         settings, detector, detection rule, missed attacks, git commit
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
from adversarial.targets import infer_attack_labels
from attribution import condattr, lookback, shats
from attribution.explain import (ERROR_METHODS, METHODS, REFERENCE_METHODS, DetectorExplainer, aggregate,
                                 background_subset, benign_windows, explain_rows)
from attribution.properties import feature_types, magnitude, stages
from attribution.protocol import (cause_symptoms, context_effect, twin_check, twin_decomposition,
                                  deletion_summary, detection_flags, instance_scores, parse_timing,
                                  randomized_model, spearman_rows, timing_arg, timing_row, validation_rows)
from attribution.ranking import (beta_weights, ensemble, first_detection, group_scores, normalise, rank_of,
                                 sample_rows, timing_ranks)
import splits
from adversarial.constants import CLASSIFIER_MODELS

RANK_KEYS = ("rank_first", "rank_mean", "rank_best", "rank_tavg")
DEFAULT_METHODS = ["MSE", "SM", "SG", "IG", "EG", "LEMNA", "VALUE", "ZSCORE", "RANDOM"]
BASELINE_METHODS = ["MSE", "LEMNA", "VALUE", "ZSCORE", "RANDOM"]
SLOW_METHODS = ("LEMNA", "SHAP", "SHATS", "CONDATTR", "FM")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dataset", default="SWAT-CLEAN", type=dataset_arg,
                    help="a dataset with an attack table (attack_table.py): SWAT(-CLEAN), WADI(-CLEAN), "
                         "BATADAL, BATADAL-2, BATADAL-2-WB, HAI, TEP or TEP:<manipulation>")
    ap.add_argument("--methods", nargs="+", default=None, choices=METHODS,
                    help=f"default {' '.join(DEFAULT_METHODS)} ({' '.join(BASELINE_METHODS)} for an IPAL "
                         "baseline); VALUE, ZSCORE and RANDOM are references that do not explain the detector; "
                         "SHAP needs the shap package (not in the container)")
    ap.add_argument("--attacks", nargs="*", type=int, default=None,
                    help="documented attack numbers (attack_table.py; default: every attack of --part)")
    ap.add_argument("--part", choices=["all", "tune", "final"], default="all",
                    help="explain the attacks that start in this part of the test file (splits.py)")
    ap.add_argument("--timing", nargs="+", type=timing_arg, default=["early", "best-guess", "practical"],
                    help="early, best-guess, practical, each optionally +N rows (practical+25); the old names "
                         "ideal and real mean early and practical")
    ap.add_argument("--detection", choices=["model", "percentile"], default="model",
                    help="when an attack counts as detected: model = the theta and window of the detector's "
                         ".json; percentile = Fung et al.'s rule, a score above the --detection-percentile of "
                         "the scores on the validation part of the training file (window 1)")
    ap.add_argument("--detection-percentile", type=float, default=99.95)
    ap.add_argument("--samples", type=int, default=150, help="consecutive rows explained per attack")
    ap.add_argument("--lemna-rows", type=int, default=20,
                    help="LEMNA, SHAP, SHATS, CONDATTR and FM explain only the first N of the --samples rows of each "
                         "attack (seconds to minutes per row on the CPU); 0: all of them")
    ap.add_argument("--shapley-output", choices=["probability", "score"], default="probability",
                    help="SHATS, CONDATTR: explain the anomaly probability sigmoid(5 (score - theta)) (the "
                         "papers) or the raw anomaly score")
    ap.add_argument("--shats-background", type=int, default=100,
                    help="SHATS: benign background windows (the paper: 500)")
    ap.add_argument("--shats-subsets", type=int, default=None,
                    help="SHATS: coalitions sampled (default 20 x features, the paper's m = 20 |G|)")
    ap.add_argument("--condattr-representation", choices=["vae", "umap", "raw"], default="vae",
                    help="CONDATTR: where the nearest benign windows are searched (the paper: vae or umap)")
    ap.add_argument("--condattr-k", type=int, default=3, help="CONDATTR: nearest benign windows (the paper: 3)")
    ap.add_argument("--condattr-stride", type=int, default=10,
                    help="CONDATTR: a benign window every N rows of the training file")
    ap.add_argument("--condattr-bank", type=int, default=20000, help="CONDATTR: at most N benign windows")
    ap.add_argument("--lookback-smooth", type=int, default=20,
                    help="LOOKBACK: rows of the moving average of each feature's anomaly signal")
    ap.add_argument("--lookback-gap", type=int, default=20,
                    help="LOOKBACK: normal rows that end an anomaly when looking back")
    ap.add_argument("--ensemble", nargs="*", default=None,
                    help="methods averaged into the 'ensemble' ranking (all must be in --methods); default: "
                         "those of MSE SM LEMNA that are in --methods, if at least two (Fung et al. averaged "
                         "MSE SM and their LEMNA: --ensemble MSE SM LEMNA-FUNG); "
                         "--ensemble with no name: none")
    ap.add_argument("--ensemble-beta", nargs="+", type=float, default=[1.0, 2.5],
                    help="weights of the methods other than MSE on the actuators (Fung et al.'s s_AVG-beta; "
                         "1: plain average, named 'ensemble'; others 'ensemble-b<beta>')")
    ap.add_argument("--deletion", type=int, default=0, metavar="K",
                    help="deletion check: delete the top 1..K features of each explained row and recompute "
                         "the score (deletion.csv); 0: off")
    ap.add_argument("--deletion-rows", type=int, default=10, help="rows per attack of the deletion check")
    ap.add_argument("--twin", choices=["auto", "train", "none"], default="auto",
                    help="the attack-free twin of the test series, for the cause/symptom metrics (twin.csv and "
                         "the ranks.csv columns n_symptoms, root_first_affected, top5_symptom, ...): train = the "
                         "training file, row by row (TEP, where it is the simulation the manipulations restart "
                         "from; checked equal before the attack); auto = train for TEP")
    ap.add_argument("--symptom-threshold", type=float, default=1.0,
                    help="a symptom: a non-manipulated feature the attack moved by more than this many "
                         "standard deviations in the explained context (against the twin)")
    ap.add_argument("--deletion-reference", choices=["pre-attack", "mean", "twin"], default="pre-attack",
                    help="the value a deleted feature takes: its last value before the attack, or its "
                         "training mean")
    ap.add_argument("--randomization", action="store_true",
                    help="model-randomisation check (randomization.csv): the attributions of the detector "
                         "with re-initialised weights (neural detectors)")
    ap.add_argument("--randomization-rows", type=int, default=5, help="rows per attack of that check")
    ap.add_argument("--series", default=None,
                    help="explain an attacked series instead of the clean test file: changed_rows.npz "
                         "(main_adversarial.py --save-series changed) or a .npz with rows / x_adv "
                         "(main_purification.py conceal, evaluate --whitebox)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-full", action="store_true",
                    help="also save the attributions over the input window (N, L, d)")
    args = ap.parse_args(argv)
    args.timing = list(dict.fromkeys(args.timing))
    return args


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


def detection(args, model, model_type, history, params, explainer, x, x_train):
    """(flags over the rows of x, the rule as a dict for config.json)."""
    kind = "max_mse" if params.get("instance_score") == "max" else "mean_mse"
    scores = instance_scores(model, model_type, history, kind, x, args.batch)
    if args.detection == "model":
        theta, window = float(params["best_theta"]), int(params["best_window"])
    else:
        rows = validation_rows(len(x_train), explainer.first_row)
        val = instance_scores(model, model_type, history, kind, x_train, args.batch, rows)
        theta, window = float(np.percentile(val[~np.isnan(val)], args.detection_percentile)), 1
    rule = dict(detection=args.detection, theta=theta, window=window, instance_score=kind)
    if args.detection == "percentile":
        rule["percentile"] = args.detection_percentile
    return detection_flags(scores, theta, window, model_type), rule


def method_scores(args, explainer, x, rows, actuators):
    """Attributions (method -> (n, L, d) or (n, d)) and per-feature scores (method -> (n, d))
    of the scored ``rows``, the ensembles included."""
    slow = [m for m in args.methods if m in SLOW_METHODS]
    attributions = explain_rows(explainer, x, rows, [m for m in args.methods if m not in slow])
    if slow:
        few = rows[:args.lemna_rows] if args.lemna_rows > 0 else rows
        attributions.update(explain_rows(explainer, x, few, slow))
    attributions = {m: attributions[m] for m in args.methods}
    scores = {m: aggregate(v) for m, v in attributions.items()}
    if args.ensemble:  # over the rows every method explained (LEMNA may explain fewer)
        common = min(len(scores[m]) for m in args.ensemble)
        for beta in args.ensemble_beta:
            name = "ensemble" if beta == 1 else f"ensemble-b{beta:g}"
            scores[name] = ensemble([scores[m][:common] for m in args.ensemble],
                                    beta_weights(args.ensemble, actuators, beta))
    return attributions, scores


def stage_ranks(scores, stage_list, stage):
    """Rank of the stage ``stage`` at the first row and of the time average."""
    labels, g = group_scores(scores, stage_list)
    k = labels.index(stage)
    _, g_avg = group_scores(normalise(scores), stage_list)
    return dict(stage_rank_first=rank_of(g[0], k), stage_rank_tavg=rank_of(g_avg.sum(axis=0), k),
                n_stages=len(labels))


def main(argv=None) -> int:
    args = parse_args(argv)
    from purification.common import git_state, load_data, load_detector
    from detector.store import resolve_cross_fit
    family = Path(args.model_dir).name
    args.model_dir = resolve_cross_fit(args.model_dir, args.dataset)
    model, model_type, history, params, name = load_detector(args.model_dir, allow_baseline=True)
    is_baseline = hasattr(model, "feature_scores")
    if args.methods is None:
        args.methods = list(BASELINE_METHODS if is_baseline else DEFAULT_METHODS)
    not_applicable = {}
    if model_type in CLASSIFIER_MODELS:  # no per-feature errors
        not_applicable.update({m: "the detector is a classifier" for m in args.methods if m in ERROR_METHODS})
    if model_type != "STAGNN" and "STAGNN" in args.methods:
        not_applicable["STAGNN"] = "the explanation of the STA-GNN detector only"
    if "SHAP" in args.methods and "SHAP" not in not_applicable:
        try:
            import shap  # noqa: F401
        except ImportError:
            not_applicable["SHAP"] = "the shap package is not installed (pip install shap)"
    if not_applicable:
        print("not applicable to " + model_type + ": " + ", ".join(f"{m} ({why})" for m, why in not_applicable.items()))
        args.methods = [m for m in args.methods if m not in not_applicable]
    if is_baseline:  # IPAL baselines are not differentiable
        gradient = [m for m in args.methods if m in ("SM", "SG", "IG", "EG", "SHAP")]
        if gradient:
            raise SystemExit(f"{model_type} is not differentiable: {gradient} need a neural detector "
                             f"(MSE, LEMNA, LEMNA-FUNG and {', '.join(REFERENCE_METHODS)} apply)")
        if args.randomization:
            print("--randomization: not applicable to an IPAL baseline (no weights to re-initialise), skipped")
            args.randomization = False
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
    out = Path(args.out or Path("outputs/attribution") / family / args.dataset.replace(":", "_") / series_name)
    out.mkdir(parents=True, exist_ok=True)

    explainer = DetectorExplainer(model, model_type, history, batch=args.batch, seed=args.seed)
    explainer.mean, explainer.std = x_train.mean(axis=0), x_train.std(axis=0)
    if any(m in args.methods for m in ("IG", "EG", "SHAP")):
        windows = benign_windows(explainer, x_train)
        explainer.baseline = windows.mean(axis=0)
        explainer.background = background_subset(windows)
    shadow = None
    if args.randomization:
        shadow = DetectorExplainer(randomized_model(model, args.seed + 1), model_type, history, batch=args.batch,
                                   seed=args.seed)
        shadow.mean, shadow.std, shadow.baseline, shadow.background = (explainer.mean, explainer.std,
                                                                       explainer.baseline, explainer.background)
    flagged, rule = detection(args, model, model_type, history, params, explainer, x, x_train)
    explainer.theta, explainer.shapley_output = float(rule["theta"]), args.shapley_output
    if "SHATS" in args.methods:
        shats.setup(explainer, x_train, background=args.shats_background, subsets=args.shats_subsets)
    if "CONDATTR" in args.methods:
        condattr.setup(explainer, x_train, args.dataset, representation=args.condattr_representation,
                       k=args.condattr_k, stride=args.condattr_stride, bank=args.condattr_bank)
    if any(m in lookback.LOOKBACK_METHODS for m in args.methods):
        lookback.setup(explainer, x_train, args.methods, smooth=args.lookback_smooth, gap=args.lookback_gap)
        if shadow is not None:
            lookback.setup(shadow, x_train, args.methods, smooth=args.lookback_smooth, gap=args.lookback_gap)
    if shadow is not None:
        shadow.shapley_output = explainer.shapley_output
        if any(m in args.methods for m in ("SHATS", "CONDATTR")):
            shadow.theta, shadow.shats_background, shadow.shats_subsets = (explainer.theta, explainer.shats_background,
                                                                           explainer.shats_subsets)
            shadow.retriever, shadow.condattr_k = explainer.retriever, explainer.condattr_k
    types = feature_types(cols, x_train)
    actuators = np.array([t != "sensor" for t in types])
    stage_list = stages(args.dataset, cols)
    attacks = select_attacks(args, len(x))
    print(f"{name}: {model_type}, input window {explainer.length} rows; {len(attacks)} attacks, "
          f"methods {' '.join(args.methods)}, timing {' '.join(args.timing)}, detection {args.detection} "
          f"(theta {rule['theta']:.4g}, window {rule['window']}), series {series_name}", flush=True)

    no_truth = [a.id for a in attacks if not a.manipulated]
    if no_truth:  # e.g. HAI attacks on points that are not recorded: nothing to rank
        print(f"attacks without a recorded manipulated feature, not explained: {no_truth}")
        attacks = [a for a in attacks if a.manipulated]
    detections = {a.id: first_detection(flagged, a.start, a.end) for a in attacks}
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    twin = None
    use_twin = args.twin == "train" or (args.twin == "auto" and args.dataset.split(":")[0] == "TEP")
    if use_twin and attacks:
        if twin_check(x, x_train, min(a.start for a in attacks)):
            twin = x_train
        else:
            print("--twin: the training file is not the attack-free twin of the test series (not equal before "
                  "the first attack); no cause/symptom metrics")
    if args.deletion_reference == "twin" and twin is None:
        raise SystemExit("--deletion-reference twin needs the attack-free twin (--twin)")
    rank_rows, deletion_rows, random_rows, twin_rows = [], [], [], []
    missed = {t: [] for t in args.timing}
    too_short = {t: [] for t in args.timing}
    for timing in args.timing:
        saved = {}
        for a in attacks:
            detect = detections[a.id]
            first = timing_row(timing, a.start, explainer.first_row, detect)
            if first is None:
                missed[timing].append(a.id)
                print(f"  [{timing}] attack {a.id}: missed by the detector", flush=True)
                continue
            rows = sample_rows(a.start, a.end, explainer.first_row, args.samples, first)
            if len(rows) == 0:
                too_short[timing].append(a.id)
                print(f"  [{timing}] attack {a.id}: no scored row from {first} to its end {a.end}", flush=True)
                continue
            t0 = time.time()
            attributions, scores = method_scores(args, explainer, x, rows, actuators)
            saved[f"rows/{a.id}"] = rows
            for m, v in scores.items():
                saved[f"{m}/{a.id}"] = v.astype(np.float32)
            if args.save_full:
                for m, v in attributions.items():
                    if v.ndim == 3:
                        saved[f"full_{m}/{a.id}"] = v.astype(np.float32)
            truth = [cols.index(f) for f in a.manipulated if f in cols]
            for f in a.manipulated:
                if f not in cols:
                    print(f"  [{timing}] attack {a.id}: {f} is not a feature of {args.dataset}, skipped")
            this_attack = []
            effect = None
            if twin is not None and truth:
                effect = context_effect(explainer, x, twin, int(rows[0]), a.start, std)
                twin_rows.append(dict(timing=timing, attack=a.id, first_row=int(rows[0]), delay=int(rows[0] - a.start),
                                      n_manipulated=len(truth),
                                      effect_root=float(np.max(effect[truth])),
                                      effect_max_symptom=float(max([effect[j] for j in range(len(cols))
                                                                     if j not in truth] or [0.0])),
                                      **twin_decomposition(explainer, x, twin, int(rows[0]), a.start, truth, effect,
                                                           args.symptom_threshold)))
            for k in truth:
                f = cols[k]
                m_info = next(m for m in a.manipulations if m["feature"] == f)
                common = dict(
                    timing=timing, attack=a.id, doc="+".join(map(str, a.doc)), feature=f,
                    pattern=m_info["pattern"], magnitude=m_info["magnitude"],
                    magnitude_data=magnitude(x_test[a.start:a.end, k], mean[k], std[k]),
                    multi=len(truth) > 1, n_manipulated=len(truth), feature_type=types[k], stage=stage_list[k],
                    attack_rows=a.length, detected=detect is not None,
                    detection_delay="" if detect is None else int(detect - a.start),
                    first_row=int(rows[0]), delay=int(rows[0] - a.start))
                for method, v in scores.items():
                    row = dict(common, samples=len(v), method=method, n_features=len(cols), **timing_ranks(v, k))
                    if effect is not None:
                        row.update(cause_symptoms(v[0], k, truth, effect, args.symptom_threshold))
                    if stage_list[k] is not None:
                        row.update(stage_ranks(v, stage_list, stage_list[k]))
                    this_attack.append(row)
            rank_rows += this_attack
            if args.deletion > 0 and truth:
                ref = (twin if args.deletion_reference == "twin" else
                       x[a.start - 1] if args.deletion_reference == "pre-attack" and a.start > 0 else mean)
                for method, v in scores.items():
                    n = min(len(v), args.deletion_rows)
                    d = deletion_summary(explainer, x, rows[:n], v[:n], truth, args.deletion, a.start, ref)
                    deletion_rows.append(dict(timing=timing, attack=a.id, method=method, k_max=args.deletion,
                                              n_manipulated=len(truth), reference=args.deletion_reference, **d))
            if shadow is not None:
                few = rows[:args.randomization_rows]
                _, rnd = method_scores(args, shadow, x, few, actuators)
                for method, v in rnd.items():
                    random_rows.append(dict(timing=timing, attack=a.id, method=method, rows=len(v),
                                            spearman=spearman_rows(scores[method][:len(v)], v)))
            ranks = {m: [r["rank_first"] for r in this_attack if r["method"] == m] for m in scores}
            print(f"  [{timing}] attack {a.id} ({a.length} rows, {len(rows)} explained from row {rows[0]}), "
                  f"rank of {'/'.join(cols[k] for k in truth)}: "
                  + " ".join(f"{m}={'/'.join(map(str, r))}" for m, r in ranks.items() if r)
                  + f"  [{time.time() - t0:.0f}s]", flush=True)
        np.savez_compressed(out / f"scores_{timing}.npz", features=np.array(cols), **saved)

    write_csv(out / "ranks.csv", rank_rows)
    summary = summarise(rank_rows)
    write_csv(out / "summary.csv", summary)
    if args.deletion > 0:
        write_csv(out / "deletion.csv", deletion_rows)
    if args.randomization:
        write_csv(out / "randomization.csv", random_rows)
    if twin_rows:
        write_csv(out / "twin.csv", twin_rows)
    config = dict(vars(args), model=name, model_type=model_type, history=history,
                  theta=params.get("best_theta"), window=params.get("best_window"), detection_rule=rule,
                  series_name=series_name, input_window=explainer.length, missed=missed, too_short=too_short,
                  detected={str(k): (None if v is None else int(v)) for k, v in detections.items()},
                  feature_types=dict(zip(cols, types)), stages=dict(zip(cols, stage_list)),
                  n_attacks=len(attacks), no_ground_truth=no_truth, twin_used=twin is not None,
                  not_applicable=not_applicable, model_family=family, runtime_seconds=time.time() - started,
                  git=git_state())
    with open(out / "config.json", "w") as fd:
        json.dump(config, fd, indent=1, default=str)
    for row in summary:
        print(f"{row['timing']:>12} {row['method']:<14} AvgRank {row['avg_rank']:.3f} (tavg {row['avg_rank_tavg']:.3f})"
              f" | ranked first {row['top1']:.2f}, top 5 {row['top5']:.2f}, top 10 {row['top10']:.2f} "
              f"({row['pairs']} attack-feature pairs)")
    print(f"wrote {out}")
    return 0


def summarise(rank_rows):
    out = []
    for timing in dict.fromkeys(r["timing"] for r in rank_rows):
        for method in dict.fromkeys(r["method"] for r in rank_rows):
            sel = [r for r in rank_rows if r["timing"] == timing and r["method"] == method]
            if not sel:
                continue
            row = dict(timing=timing, method=method, pairs=len(sel), attacks=len({r["attack"] for r in sel}))
            row["avg_rank"] = float(np.mean([r["rank_first"] / r["n_features"] for r in sel]))
            row["avg_rank_tavg"] = float(np.mean([r["rank_tavg"] / r["n_features"] for r in sel]))
            row.update({k: float(np.mean([r[k] for r in sel])) for k in RANK_KEYS})
            for k in (1, 5, 10):
                row[f"top{k}"] = float(np.mean([r["rank_first"] <= k for r in sel]))
            staged = [r for r in sel if "stage_rank_first" in r]
            if staged:
                row["stage_top1"] = float(np.mean([r["stage_rank_first"] == 1 for r in staged]))
            out.append(row)
    return out


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items()})


if __name__ == "__main__":
    sys.exit(main())
