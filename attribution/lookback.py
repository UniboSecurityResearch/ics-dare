"""Look back from the alarm: rank the features by when their own anomaly began.

Attribution is possible only when the detector raises an alarm, and by then an attack
on one feature has usually propagated through the control loops to others (the
symptoms, attribution/EVALUATION.md). The feature an attack manipulates is the first to
deviate. This method looks back over the whole history before the explained row
(nothing tells how far back the attack began) and, for each feature, finds the start of
its current anomaly; the earliest comes first.

Per feature, a signal of anomaly, smoothed by a trailing moving average of ``smooth``
rows, is abnormal where it exceeds its 99.5th percentile on the validation part of the
training file (benign data):

  LOOKBACK     the detector's own per-feature error (the squared prediction error of a
               forecaster, the reconstruction error of TVAE, the per-feature score of an
               IPAL baseline): what the detector cannot predict
  LOOKBACK-ZR  abnormal if that error OR the distance from the training mean,
               |x - mean| / std, is (a classifier, which has no per-feature error, uses
               the distance alone)

A feature is a candidate if it was abnormal in the last ``gap`` rows; its onset is the
start of that abnormal run, gaps of at most ``gap`` normal rows allowed. Candidates
come first, by onset (earliest first), ties broken by the current level (smoothed signal
/ threshold); the other features follow by level. The scores are (n, d), like MSE.

It uses only what an operator has: the measured series up to the explained row, benign
training data and the detector. The attack start and the attack-free twin are not used.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

LOOKBACK_METHODS = ("LOOKBACK", "LOOKBACK-ZR")


def _smooth(a: np.ndarray, width: int) -> np.ndarray:
    """Trailing moving average along the rows (the first rows average what there is)."""
    if width <= 1:
        return np.asarray(a, dtype=np.float64)
    c = np.cumsum(np.asarray(a, dtype=np.float64), axis=0)
    out = c.copy()
    out[width:] = c[width:] - c[:-width]
    counts = np.minimum(np.arange(1, len(a) + 1), width)[:, None]
    return out / counts


def _errors(explainer, x: np.ndarray, rows: np.ndarray, batch: int = 4096) -> np.ndarray:
    out = [explainer.errors(explainer.inputs(x, rows[i:i + batch]), np.asarray(x[rows[i:i + batch]]))
           for i in range(0, len(rows), batch)]
    return np.concatenate(out) if out else np.empty((0, x.shape[1]))


def _signals(explainer, x: np.ndarray, rows: np.ndarray, kinds: Sequence[str], smooth: int) -> Dict[str, np.ndarray]:
    out = {}
    if "R" in kinds:
        out["R"] = _smooth(_errors(explainer, x, rows), smooth)
    if "Z" in kinds:
        mean, std = explainer._stats(x.shape[1])
        out["Z"] = _smooth(np.abs((np.asarray(x[rows], np.float64) - mean) / std), smooth)
    return out


def _kinds(explainer, method: str):
    if explainer.classifier:
        return ("Z",)
    return ("R",) if method == "LOOKBACK" else ("R", "Z")


def setup(explainer, x_train: np.ndarray, methods: Sequence[str], smooth: int = 20, gap: int = 20,
          percentile: float = 99.5) -> None:
    """Thresholds of the signals on the validation part of the training file."""
    from .protocol import validation_rows
    kinds = sorted({k for m in methods if m in LOOKBACK_METHODS for k in _kinds(explainer, m)})
    rows = validation_rows(len(x_train), explainer.first_row)
    sig = _signals(explainer, x_train, rows, kinds, smooth)
    explainer.lookback = dict(smooth=int(smooth), gap=int(gap),
                              thresholds={k: np.maximum(np.percentile(v, percentile, axis=0), 1e-12)
                                          for k, v in sig.items()},
                              cache={})


def _runs(abnormal: np.ndarray, gap: int):
    """Per feature: its abnormal indices and, for each, where its run began (runs merge
    across gaps of at most ``gap`` normal rows)."""
    out = []
    for j in range(abnormal.shape[1]):
        hits = np.flatnonzero(abnormal[:, j])
        starts = np.empty_like(hits)
        if len(hits):
            new = np.r_[True, np.diff(hits) > gap + 1]
            starts = hits[np.maximum.accumulate(np.where(new, np.arange(len(hits)), 0))]
        out.append((hits, starts))
    return out


def _series(explainer, x: np.ndarray, kinds):
    """The runs and levels of every scorable row of ``x`` (cached per series)."""
    lb = explainer.lookback
    key = (id(x), x.shape, tuple(kinds))
    if key not in lb["cache"]:
        lb["cache"].clear()
        rows = np.arange(explainer.first_row, len(x), dtype=np.int64)
        sig = _signals(explainer, x, rows, kinds, lb["smooth"])
        level = np.max([sig[k] / lb["thresholds"][k] for k in kinds], axis=0)
        lb["cache"][key] = (rows, _runs(level > 1.0, lb["gap"]), level)
    return lb["cache"][key]


def onsets(runs, end: int, gap: int) -> np.ndarray:
    """Per feature, the index where the abnormal run that is current at ``end`` began, or
    -1 if the feature was not abnormal in the last ``gap`` rows."""
    out = np.full(len(runs), -1, dtype=np.int64)
    for j, (hits, starts) in enumerate(runs):
        k = np.searchsorted(hits, end, side="right") - 1
        if k >= 0 and end - hits[k] <= gap:
            out[j] = starts[k]
    return out


def explain(explainer, x: np.ndarray, rows: Sequence[int], method: str = "LOOKBACK") -> np.ndarray:
    """Scores (n, d) of the explained ``rows`` of the series ``x``: earlier onset, higher."""
    if getattr(explainer, "lookback", None) is None:
        raise ValueError("LOOKBACK needs its thresholds (attribution.lookback.setup)")
    kinds = _kinds(explainer, method)
    scored, runs, level = _series(explainer, np.asarray(x), kinds)
    gap = explainer.lookback["gap"]
    out = np.empty((len(rows), x.shape[1]), dtype=np.float64)
    n = len(scored)
    for i, r in enumerate(np.asarray(rows, dtype=np.int64)):
        end = int(r) - explainer.first_row
        on = onsets(runs, end, gap)
        current = 0.5 * np.minimum(level[end], 1e3) / 1e3  # < 1: breaks ties of onset only
        out[i] = np.where(on >= 0, 10.0 + (n - on), 0.0) + current
    return out
