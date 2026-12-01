"""Train an IPAL baseline (baselines/) and store it as a model folder of this repository.

    python3 main_train_baseline.py KIND DATASET --run_name NAME [--setting key=value ...] [--tune] [--seed S]

KIND is one of MINMAX HISTOGRAM STEADYTIME AUTOREGRESSION GECO ISOLATIONFOREST
(detector/store.BASELINE_MODELS). The standardised data are those of main_train.py: with
models/<BASE>_scaler.pkl present the saved scaler is used (purification.common.load_data,
nothing is rewritten), otherwise data_loader fits and saves it.

Operating point:
* native (default): IPAL's own decision. The baseline is fitted on every training row; a
  row is an alarm when its largest feature score is > 1, i.e. theta = 1.0, window = 1,
  instance score "max".
* --tune: the baseline is fitted on the first 80 % of the training rows; theta is a
  percentile of the instance scores of the last 20 % (validation) and theta and window
  are chosen on the tuning part of the test file exactly as main_train.py does
  (purification.calibration.grid_search: F1, FPR <= 0.05, main_train's default grids).

Either way the metrics are those of main_train.py on the final part of the test file
(splits.bounds): detection_rule(instance scores, theta, window) on the scored rows of
the part (each part is scored on its own, its first ``history`` rows are not scored),
Yhat[window-1:], normalize_array_length. Output: models/<run_name>/<KIND>-<DATASET>.json
(and .pkl for ISOLATIONFOREST), read by detector/store.py and
adversarial/io_utils.load_model_adapter.

--setting key=value overrides a setting of the detector (baselines/README.md); the value
is read as JSON when possible (100, 1.5, null, true, ["a","b"]), else as a string.
--seed fixes the random state of ISOLATIONFOREST (IPAL's default is None, not reproducible)
unless --setting random_state=... is given.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, Optional, Sequence

import numpy as np

TUNE_MAX_FPR = 0.05
VALIDATION_SHARE = 0.2  # main_train.py's chronological validation split (train_test_split, shuffle=False)


def parse_setting(text: str):
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"--setting expects key=value, got {text!r}")
    try:
        parsed = json.loads(value)
    except ValueError:
        parsed = value
    return key.strip(), parsed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    from data_loader import dataset_arg
    from detector.store import BASELINE_MODELS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("kind", type=str.upper, choices=BASELINE_MODELS, help="the IPAL baseline")
    parser.add_argument("dataset", type=dataset_arg, help="dataset (data_loader.py)")
    parser.add_argument("--run_name", "--run-name", dest="run_name", default="results",
                        help="model folder models/<run_name>/ (created if missing)")
    parser.add_argument("--setting", action="append", default=[], type=parse_setting, metavar="KEY=VALUE",
                        help="a setting of the detector, repeatable (baselines/README.md)")
    parser.add_argument("--tune", action="store_true",
                        help="choose a percentile threshold and a window like main_train.py instead of IPAL's rule")
    parser.add_argument("--seed", type=int, default=2021, help="random seed (ISOLATIONFOREST's random_state)")
    return parser.parse_args(argv)


def load_dataset(dataset: str):
    """(x_train, x_test, y_test, columns): standardised as main_train.py does."""
    import data_loader
    base = data_loader.base_dataset(dataset)
    if os.path.exists(os.path.join("models", f"{base}_scaler.pkl")):
        from purification.common import load_data
        x_train, x_test, y_test, cols = load_data(dataset)
    else:
        print(f"models/{base}_scaler.pkl not found: fitting and saving the scaler (data_loader.load_train_data)")
        x_train, cols = data_loader.load_train_data(dataset)
        x_test, y_test, test_cols = data_loader.load_test_data(dataset)
        if [str(c) for c in test_cols] != [str(c) for c in cols]:
            raise SystemExit("training and test columns differ")
    return (np.asarray(x_train, dtype=np.float64), np.asarray(x_test, dtype=np.float64), np.asarray(y_test),
            [str(c) for c in cols])


def detection_metrics(scores: np.ndarray, labels: np.ndarray, theta: float, window: int) -> Dict[str, float]:
    """main_train.py's final metrics: detection_rule, Yhat[window-1:], normalize_array_length."""
    import metrics
    import utils
    from detector.detector import detection_rule
    yhat = np.asarray(detection_rule(np.asarray(scores, dtype=np.float64), theta, window)).astype(int)[window - 1:]
    yhat, y = utils.normalize_array_length(yhat, np.asarray(labels).astype(int))
    return dict(f1=float(metrics.f1_score(yhat, y)), precision=float(metrics.precision(yhat, y)),
                recall=float(metrics.recall(yhat, y)), fpr=float(metrics.false_positive_rate(yhat, y)))


def part_scores(model, x_test: np.ndarray, labels: np.ndarray, start: int, end: int):
    """Instance scores and labels of the scored rows of the test rows [start, end), the
    part scored on its own (as main_train.py cuts the test file)."""
    part = x_test[start:end]
    rows = np.arange(model.history, len(part), dtype=np.int64)
    if len(rows) == 0:
        raise SystemExit(f"the part [{start}, {end}) of the test file is shorter than the history ({model.history})")
    return model.instance_scores(part, rows), np.asarray(labels[start:end])[rows].astype(int)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    import splits
    from adversarial.targets import infer_attack_labels
    from baselines import BASELINES

    kind, dataset = args.kind, args.dataset
    settings = dict(args.setting)
    cls = BASELINES[kind]
    unknown = sorted(set(settings) - set(cls.DEFAULTS))
    if unknown:
        raise SystemExit(f"{kind}: unknown settings {unknown}; valid: {', '.join(sorted(cls.DEFAULTS))}")
    if kind == "ISOLATIONFOREST" and "random_state" not in settings:
        settings["random_state"] = args.seed
    np.random.seed(args.seed)

    x_train, x_test, y_test, cols = load_dataset(dataset)
    labels = np.asarray(infer_attack_labels(dataset, np.asarray(y_test)), dtype=bool)
    bounds = splits.bounds(dataset, len(x_test))
    n = len(x_train)
    n_fit = n - int(math.ceil(VALIDATION_SHARE * n)) if args.tune else n

    model = cls(**settings)
    print(f"{kind} on {dataset}: fitting on {n_fit} training rows, settings {model.settings}", flush=True)
    t0 = time.time()
    model.fit(x_train[:n_fit], cols)
    fit_seconds = time.time() - t0
    print(f"fitted in {fit_seconds:.1f}s, history {model.history}", flush=True)

    t0 = time.time()
    final_start, final_end = bounds.part("final")
    final_scores, final_labels = part_scores(model, x_test, labels, final_start, final_end)
    record: Dict[str, object] = {}
    if args.tune:
        from purification.calibration import grid_search
        from purification.common import GRIDS
        percentiles, windows = GRIDS["repo"]  # main_train.py's default grids
        val_rows = np.arange(max(n_fit, model.history), n, dtype=np.int64)
        if len(val_rows) == 0:
            raise SystemExit("no validation row to score (history longer than the training rows?)")
        val_scores = model.instance_scores(x_train, val_rows)
        tune_scores, tune_labels = part_scores(model, x_test, labels, *bounds.part("tune"))
        result = grid_search(val_scores, tune_scores, tune_labels, final_scores, final_labels, kind,
                             percentiles, windows, metric="F1", max_fpr=TUNE_MAX_FPR)
        theta, window, percentile = float(result["theta"]), int(result["window"]), float(result["percentile"])
        record.update(selection_metric="F1", threshold_max_fpr=TUNE_MAX_FPR,
                      tune_selection_value=result["tune_selection_value"], tune_fpr=result["tune_fpr"],
                      validation_rows=int(len(val_rows)))
    else:
        theta, window, percentile = 1.0, 1, None
    final = detection_metrics(final_scores, final_labels, theta, window)
    score_seconds = time.time() - t0

    name = f"{kind}-{dataset}"
    folder = os.path.join("models", args.run_name)
    os.makedirs(folder, exist_ok=True)
    others = [f for f in os.listdir(folder) if f.endswith(".json") and f != name + ".json"
              and not f.startswith(("defense", "calib"))]
    if others:
        print(f"WARNING: {folder} holds other model .json files {others}: a model folder must hold one detector "
              "(detector/store.py)")
    record.update({
        "model_type": kind,
        "history": int(model.history),
        "best_theta": float(theta),
        "best_window": int(window),
        "instance_score": "max",
        "threshold_percentile": percentile,
        "operating_point": "tuned" if args.tune else "native",
        "final_f1": final["f1"],
        "final_precision": final["precision"],
        "final_recall": final["recall"],
        "final_fpr": final["fpr"],
        "dataset": dataset,
        "columns": cols,
        "fit_rows": int(n_fit),
        "train_seed": int(args.seed),
        "fit_seconds": round(fit_seconds, 3),
        "score_seconds": round(score_seconds, 3),
    })
    # metrics are undefined on a part without attacks (the final part of the TEP files):
    # null in the .json, not NaN (the baseline state itself must be finite)
    for key in ("final_f1", "final_precision", "final_recall", "final_fpr"):
        value = record[key]
        if value is None or not math.isfinite(float(value)):
            record[key] = None
    path = model.save(os.path.join(folder, name), extra=record)
    fmt = lambda v: "undefined" if v is None or not math.isfinite(float(v)) else f"{v:.4f}"
    print(f"Final F1={fmt(final['f1'])} precision={fmt(final['precision'])} recall={fmt(final['recall'])} "
          f"FPR={fmt(final['fpr'])} at theta={theta:.6g}, window={window}"
          + ("" if percentile is None else f", percentile={percentile}") + f" ({record['operating_point']})")
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
