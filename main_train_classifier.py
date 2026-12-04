#!/usr/bin/env python3
"""Train ShaTS's detector, a supervised window classifier (detector/bilstm.py), on the TEP
manipulations of Fung et al., with cross-fitting.

The repository's other detectors never see an attack; this one is trained on labelled
attacks (ShaTS, sec. 5.2-5.3). So that no manipulation run is explained by a model that
was trained on it, nor on another attack on the same feature, the runs are grouped by
their attacked feature (the suffix of the run name: s8, a3, ...), the groups are split
into ``--folds`` folds, and the model of fold k is trained on the runs of the other folds
and tested on those of fold k. main_attribution.py --model-dir <family> picks the fold of
each run (detector/store.py, resolve_cross_fit).

Training data of a fold: the windows of the attack-free training file (its first 80 %;
the last 20 % is the validation part main_attribution.py takes thresholds from) and of
the training runs, rows --rows of each (the attack is rows 10000-13999), one window every
--stride rows, the label of a window that of its last row; 20 % of the training runs
(and the last 20 % of the training file) for validation.

    python3 main_train_classifier.py --run-name tep_bilstm_shats
    # writes models/tep_bilstm_shats/folds.json and models/tep_bilstm_shats/fold<k>/BILSTM-TEP-...{json,h5}
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time

import numpy as np


def manipulations(directory: str = "data/TEP/manipulations"):
    names = sorted(os.path.basename(f)[len("TEP_test_"):-4] for f in glob.glob(os.path.join(directory, "TEP_test_*.csv")))
    if not names:
        raise SystemExit(f"no TEP manipulations in {directory} (python3 data/TEP/prepare_TEP.py extract ...)")
    return names


def target(name: str) -> str:
    """The attacked feature of a run, e.g. cons_p2s_s8 -> s8."""
    m = re.match(r"^[a-z]+_[mp]\d+s_([sa]\d+)$", name)
    if not m:
        raise SystemExit(f"unexpected TEP manipulation name {name!r}")
    return m.group(1)


def assign_folds(names, folds: int, seed: int):
    """{run: fold}: the attacked features shuffled (seed) and dealt round-robin."""
    groups = sorted({target(n) for n in names})
    order = np.random.default_rng(seed).permutation(len(groups))
    fold_of = {groups[g]: i % folds for i, g in enumerate(order)}
    return {n: fold_of[target(n)] for n in names}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-name", default="tep_bilstm_shats")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--rows", type=int, nargs=2, default=[9000, 17000],
                    help="rows of each training run used (the attack is 10000-13999)")
    ap.add_argument("--stride", type=int, default=3, help="a window every N rows (ShaTS: 3)")
    ap.add_argument("--history", type=int, default=9, help="window = history + 1 rows (ShaTS: 10)")
    ap.add_argument("--units", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--focal-alpha", type=float, default=1.0)
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--only-fold", type=int, default=None, help="train only this fold")
    ap.add_argument("--max-runs", type=int, default=None, help="at most N training runs per fold (tests)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def run_windows(det, x, y, rows, stride):
    lo, hi = max(int(rows[0]), det.window - 1), min(int(rows[1]), len(x))
    idx = np.arange(lo, hi, stride, dtype=np.int64)
    return det.windows(x, idx), np.asarray(y[idx] > 0, np.float32)


def main(argv=None) -> int:
    args = parse_args(argv)
    import tensorflow as tf
    from adversarial.io_utils import load_scaler
    from data_loader import load_test_data, load_train_data
    from detector.bilstm import StackedBiLSTM
    tf.keras.utils.set_random_seed(args.seed)

    names = manipulations()
    fold_of = assign_folds(names, args.folds, args.seed)
    family = os.path.join("models", args.run_name)
    os.makedirs(family, exist_ok=True)
    scaler = load_scaler("TEP")
    raw, cols = load_train_data("TEP", no_transform=True)
    benign = scaler.transform(np.asarray(raw)).astype(np.float32)
    split = int(len(benign) * 0.8)
    params = dict(history=args.history, units=args.units, layers=args.layers, dropout=args.dropout, lr=args.lr,
                  epochs=args.epochs, batch_size=args.batch, focal_alpha=args.focal_alpha,
                  focal_gamma=args.focal_gamma, stride=args.stride)
    folds = [args.only_fold] if args.only_fold is not None else range(args.folds)
    for k in folds:
        started = time.time()
        test_runs = [n for n in names if fold_of[n] == k]
        train_runs = [n for n in names if fold_of[n] != k]
        rng = np.random.default_rng(args.seed + k)
        train_runs = list(rng.permutation(train_runs))
        if args.max_runs:
            train_runs = train_runs[:args.max_runs]
        n_val = max(1, len(train_runs) // 5)
        val_runs, fit_runs = sorted(train_runs[:n_val]), sorted(train_runs[n_val:])
        det = StackedBiLSTM(nI=benign.shape[1], **params)
        xs, ys, vx, vy = [], [], [], []
        w, l = run_windows(det, benign, np.zeros(len(benign)), (det.window - 1, split), args.stride)
        xs.append(w), ys.append(l)
        w, l = run_windows(det, benign, np.zeros(len(benign)), (split + det.window - 1, len(benign)), args.stride)
        vx.append(w), vy.append(l)
        for runs, X, Y in ((fit_runs, xs, ys), (val_runs, vx, vy)):
            for n in runs:
                x, y, _ = load_test_data(f"TEP:{n}", scaler=scaler)
                w, l = run_windows(det, np.asarray(x, np.float32), np.asarray(y), args.rows, args.stride)
                X.append(w), Y.append(l)
        X, Y = np.concatenate(xs), np.concatenate(ys)
        VX, VY = np.concatenate(vx), np.concatenate(vy)
        print(f"fold {k}: {len(fit_runs)} training runs + {len(val_runs)} validation runs "
              f"({len(X)} windows, {Y.mean():.1%} attack; validation {len(VX)}, {VY.mean():.1%}); "
              f"held out: {len(test_runs)} runs on {len({target(n) for n in test_runs})} features", flush=True)
        det.create_model()
        det.train(X, Y, validation=(VX, VY), seed=args.seed + k)
        p = det.inner.predict(VX, batch_size=4096, verbose=0)[:, 0]
        pred = p > 0.5
        tp, fp, fn = int(np.sum(pred & (VY > 0))), int(np.sum(pred & (VY == 0))), int(np.sum(~pred & (VY > 0)))
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        print(f"fold {k}: validation precision {prec:.3f}, recall {rec:.3f} at 0.5 "
              f"[{time.time() - started:.0f}s]", flush=True)
        det.params.update(nI=int(benign.shape[1]), best_theta=0.5, best_window=1, fold=k, folds=args.folds,
                          heldout=test_runs, trained_on=fit_runs, validated_on=val_runs, rows=list(args.rows),
                          seed=args.seed, validation_precision=prec, validation_recall=rec,
                          features=[str(c) for c in cols], train_seconds=time.time() - started)
        out = os.path.join(family, f"fold{k}")
        os.makedirs(out, exist_ok=True)
        det.save(os.path.join(out, f"BILSTM-TEP-hist{args.history}-units{args.units}-l{args.layers}"))
    mapping = {n: f"fold{fold_of[n]}" for n in names}
    with open(os.path.join(family, "folds.json"), "w") as fd:
        json.dump(dict(folds=args.folds, seed=args.seed, grouping="attacked feature", test_fold=mapping,
                       feature_fold={target(n): fold_of[n] for n in names}), fd, indent=1)
    print(f"wrote {family}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
