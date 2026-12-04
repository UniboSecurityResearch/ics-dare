#!/usr/bin/env python3
"""The synthetic attribution benchmark of Fung et al. (NDSS 2024, Appendix C).

A benign input window X of the training file and a target Y with no error (Y = F(X), the
detector's own prediction); feature j of X is shifted by --magnitude standard deviations
at every row of the window, and the attribution of F(X') against Y should rank j first.
Repeated for every feature j, the AvgRank (rank / number of features) of each method
measures it with no process noise and no response of the plant. Fung et al. used one
window (training row 50000) and found SM, SHAP and LEMNA well ahead of the raw errors
(MSE), which by construction see the shift only through the prediction.

    python3 -m tools.attribution_synthetic --model-dir models/tep_cnn_s7 --dataset TEP
    python3 -m tools.attribution_synthetic --model-dir models/tep_cnn_s7 --dataset TEP \\
        --windows 10 --where window+target          # the shift also in the target row

--target observed takes the recorded next row as Y, as Fung et al.'s code does
(main_benchmark.py: the window's benign target, so the error is not zero);
--where window+target also shifts feature j of Y, as a real manipulation that lasts
does (then the raw error sees it directly). An IPAL baseline judges the window itself:
its "target" is the window's last row, shifted with the rest.

Outputs (--out, default outputs/attribution/<model folder>/<dataset>/synthetic_<where>):
  synthetic.csv   one row per (window row, feature, method): rank, feature type
  summary.csv     per method: AvgRank, mean rank, share ranked first, per feature type
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from attribution.explain import METHODS, DetectorExplainer, aggregate, background_subset, benign_windows
from attribution.properties import FEATURE_TYPES, feature_types
from attribution.protocol import instance_scores, validation_rows
from attribution import condattr, shats
from attribution.ranking import rank_of
from data_loader import dataset_arg


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dataset", required=True, type=dataset_arg, help="its training file gives the windows")
    ap.add_argument("--methods", nargs="+", default=None, choices=METHODS,
                    help="default MSE SM SG IG EG LEMNA VALUE ZSCORE RANDOM (MSE LEMNA VALUE ZSCORE RANDOM for "
                         "an IPAL baseline)")
    ap.add_argument("--windows", type=int, default=1,
                    help="benign windows, evenly spaced over the validation part of the training file")
    ap.add_argument("--rows", nargs="*", type=int, default=None,
                    help="the scored training rows instead (Fung et al.: 50000)")
    ap.add_argument("--magnitude", type=float, default=2.0, help="shift in training standard deviations")
    ap.add_argument("--target", choices=["prediction", "observed"], default="prediction")
    ap.add_argument("--where", choices=["window", "window+target"], default="window")
    ap.add_argument("--out", default=None)
    ap.add_argument("--shapley-output", choices=["probability", "score"], default="probability",
                    help="SHATS, CONDATTR: explain the anomaly probability sigmoid(5 (score - theta)) (the "
                         "papers) or the raw anomaly score")
    ap.add_argument("--shats-background", type=int, default=100)
    ap.add_argument("--condattr-representation", choices=["vae", "umap", "raw"], default="vae")
    ap.add_argument("--detection-percentile", type=float, default=99.95,
                    help="SHATS and CONDATTR: the threshold of the anomaly probability, this percentile of "
                         "the validation scores")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def synthetic_ranks(explainer: DetectorExplainer, x_train: np.ndarray, row: int, methods, magnitude: float,
                    target: str, where: str, std: np.ndarray):
    """method -> ranks (d,) of every shifted feature for the window of training ``row``."""
    base = explainer.inputs(x_train, [row])  # (1, L, d)
    d = base.shape[-1]
    if explainer.is_baseline or target == "observed":
        y = np.asarray(x_train[row], dtype=np.float32)
    else:
        y = explainer.predict(base)[0].astype(np.float32)
    shift = (magnitude * np.where(std > 0, std, 1.0)).astype(np.float32)
    pert = np.repeat(base, d, axis=0)
    obs = np.repeat(y[None], d, axis=0)
    for j in range(d):
        pert[j, :, j] += shift[j]
        if where == "window+target":
            obs[j, j] += shift[j]
    out = {}
    for m in methods:
        scores = aggregate(explainer.explain(m, pert, obs))
        out[m] = np.array([rank_of(scores[j], j) for j in range(d)])
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    from purification.common import git_state, load_data, load_detector
    model, model_type, history, params, name = load_detector(args.model_dir, allow_baseline=True)
    is_baseline = hasattr(model, "feature_scores")
    if args.methods is None:
        args.methods = (["MSE", "LEMNA", "VALUE", "ZSCORE", "RANDOM"] if is_baseline
                        else ["MSE", "SM", "SG", "IG", "EG", "LEMNA", "VALUE", "ZSCORE", "RANDOM"])
    if is_baseline and any(m in args.methods for m in ("SM", "SG", "IG", "EG", "SHAP")):
        raise SystemExit(f"{model_type} is not differentiable: use MSE, LEMNA, LEMNA-FUNG, VALUE, ZSCORE, RANDOM")
    started = time.time()
    x_train, _, _, cols = load_data(args.dataset)
    explainer = DetectorExplainer(model, model_type, history, batch=args.batch, seed=args.seed)
    std = x_train.std(axis=0)
    explainer.mean, explainer.std = x_train.mean(axis=0), std
    if any(m in args.methods for m in ("IG", "EG", "SHAP")):
        windows = benign_windows(explainer, x_train)
        explainer.baseline = windows.mean(axis=0)
        explainer.background = background_subset(windows)
    if any(m in args.methods for m in ("SHATS", "CONDATTR")):
        val = validation_rows(len(x_train), explainer.first_row)
        scores = instance_scores(model, model_type, history, "max_mse" if params.get("instance_score") == "max" else "mean_mse",
                                 x_train, args.batch, val)
        explainer.theta = float(np.percentile(scores[~np.isnan(scores)], args.detection_percentile))
        explainer.shapley_output = args.shapley_output
        if "SHATS" in args.methods:
            shats.setup(explainer, x_train, background=args.shats_background)
        if "CONDATTR" in args.methods:
            condattr.setup(explainer, x_train, args.dataset, representation=args.condattr_representation)
    if args.rows:
        rows = np.asarray(args.rows, dtype=np.int64)
    else:
        val = validation_rows(len(x_train), explainer.first_row)
        rows = val[np.linspace(0, len(val) - 1, num=args.windows + 2).astype(np.int64)[1:-1]]
    types = feature_types(cols, x_train)
    out = Path(args.out or Path("outputs/attribution") / Path(args.model_dir).name / args.dataset.replace(":", "_")
               / f"synthetic_{args.where.replace('+', '_')}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {model_type}, {len(cols)} features, windows at training rows {rows.tolist()}, "
          f"shift {args.magnitude:g} std in the {args.where}, target {args.target}", flush=True)

    records = []
    for r in rows:
        t0 = time.time()
        ranks = synthetic_ranks(explainer, x_train, int(r), args.methods, args.magnitude, args.target, args.where,
                                std)
        for m, rk in ranks.items():
            records += [dict(row=int(r), feature=cols[j], feature_type=types[j], method=m, rank=int(rk[j]))
                        for j in range(len(cols))]
        print(f"  row {r}: " + " ".join(f"{m}={np.mean(rk) / len(cols):.3f}" for m, rk in ranks.items())
              + f"  [{time.time() - t0:.0f}s]", flush=True)

    summary = []
    for m in args.methods:
        sel = [x for x in records if x["method"] == m]
        rk = np.array([x["rank"] for x in sel], dtype=np.float64)
        row = dict(method=m, pairs=len(sel), avg_rank=float(rk.mean() / len(cols)), mean_rank=float(rk.mean()),
                   top1=float(np.mean(rk == 1)))
        for t in FEATURE_TYPES:
            sub = [x["rank"] for x in sel if x["feature_type"] == t]
            if sub:
                row[f"avg_rank_{t.replace(' ', '_')}"] = float(np.mean(sub) / len(cols))
        summary.append(row)
    for path, rows_ in ((out / "synthetic.csv", records), (out / "summary.csv", summary)):
        keys = list(dict.fromkeys(k for r in rows_ for k in r))
        with open(path, "w", newline="") as fd:
            w = csv.DictWriter(fd, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows_)
    with open(out / "config.json", "w") as fd:
        json.dump(dict(vars(args), model=name, model_type=model_type, history=history, rows=rows.tolist(),
                       n_features=len(cols), runtime_seconds=time.time() - started, git=git_state()),
                  fd, indent=1, default=str)
    for s in summary:
        print(f"{s['method']:<8} AvgRank {s['avg_rank']:.3f}  mean rank {s['mean_rank']:.1f}  first {s['top1']:.2f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
