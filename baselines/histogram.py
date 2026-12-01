# Ported from ipal_ids_framework (github.com/ipal-ids/ipal_ids_framework, commit 0d71866), MIT licence, Copyright (c) 2021 FKIE-CAD; see baselines/LICENSE-ipal_ids_framework. Changes: baselines/README.md.
"""Histogram (ids/simple/histogram.py of IPAL).

IPAL's description: "The Histogram approach tracks the process values' distribution
within a fixed-sized window and tests whether it is in line with a histogram seen during
training. [...] The histograms are created by counting the number of times each distinct
value appears in a sliding window. We merge them into a single histogram that covers each
value's minimum and maximum occurrences across all distinct fixed-sized windows. [...]
Histogram only applies for process values with a few distinct values."

Training, per feature with at most ``discrete_threshold`` distinct values: for each value
v the minimum and maximum number of occurrences of v over all windows of ``window_size``
consecutive training rows, and delta_v = (max - min) / 2. Other features are ignored.

Detection (IPAL), per discrete feature at row r:
* a value never seen in training: alert (and the value is NOT added to the window);
* otherwise the value enters the sliding window of the last ``window_size`` known values;
  once the window is full, alert if for some v the count c_v is outside
  [min_v - err_v, max_v + err_v], err_v = delta_v * threshold.

Bounded history. IPAL's window holds the last ``window_size`` KNOWN values, which span
more than ``window_size`` rows when unknown values were skipped. The port looks back
history = window_size - 1 + unknown_slack rows: it is exact while those rows hold at most
``unknown_slack`` unknown values of the feature; with more, the window cannot be filled
from the history and the histogram test is skipped (as IPAL does while its window is not
full).

Score: UNKNOWN_SCORE for an unknown value; else the largest over v of overshoot_v / err_v
(1 + overshoot_v when err_v == 0), overshoot_v = distance of c_v to [min_v, max_v]; 0
for ignored features. Score > 1 <=> IPAL's alert.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .base import UNKNOWN_SCORE, Baseline, range_score


class Histogram(Baseline):
    kind = "HISTOGRAM"
    ipal_name = "Histogram"
    DEFAULTS: Dict[str, Any] = {
        "window_size": 100,
        "threshold": 1.0,
        "discrete_threshold": 10,
        "unknown_slack": 100,  # port only: extra rows of history for skipped unknown values
    }

    def _fit(self, x: np.ndarray) -> None:
        w = int(self.settings["window_size"])
        if w < 1:
            raise ValueError("window_size must be >= 1")
        if len(x) < w:
            raise ValueError(f"Histogram needs at least window_size={w} training rows, got {len(x)}")
        self.model: List[Optional[Dict[str, np.ndarray]]] = []
        for j in range(x.shape[1]):
            vals = np.unique(x[:, j])
            if len(vals) > self.settings["discrete_threshold"]:
                self.model.append(None)  # not discrete: ignored
                continue
            codes = np.searchsorted(vals, x[:, j])
            onehot = codes[:, None] == np.arange(len(vals))[None, :]
            cum = np.vstack([np.zeros((1, len(vals)), dtype=np.int64), np.cumsum(onehot, axis=0)])
            counts = cum[w:] - cum[:-w]  # occurrences in every full window of w rows
            hmin, hmax = counts.min(axis=0), counts.max(axis=0)
            self.model.append({"values": vals, "min": hmin.astype(np.float64), "max": hmax.astype(np.float64),
                               "deltas": (hmax - hmin) / 2})
        self.history = w - 1 + int(self.settings["unknown_slack"])

    def _scores(self, xs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        w = int(self.settings["window_size"])
        h = self.history
        out = np.zeros((len(rows), xs.shape[1]))
        for j, m in enumerate(self.model):
            if m is None:
                continue
            v = xs[:, j]
            known = np.isin(v, m["values"])
            row_known = known[rows]
            out[~row_known, j] = UNKNOWN_SCORE
            if not np.any(row_known):
                continue
            idx_known = np.flatnonzero(known)
            codes = np.searchsorted(m["values"], v[idx_known])
            onehot = codes[:, None] == np.arange(len(m["values"]))[None, :]
            cum = np.vstack([np.zeros((1, onehot.shape[1]), dtype=np.int64), np.cumsum(onehot, axis=0)])
            r = rows[row_known]
            pos = np.searchsorted(idx_known, r)              # position of r among the known rows
            first = pos + 1 - w                              # first known row of the window
            full = first >= 0
            full[full] = idx_known[first[full]] >= r[full] - h  # the window fits in the history
            score = np.zeros(len(r))
            if np.any(full):
                counts = (cum[pos[full] + 1] - cum[first[full]]).astype(np.float64)
                err = m["deltas"] * self.settings["threshold"]
                alert = (counts < m["min"] - err) | (m["max"] + err < counts)
                score[full] = range_score(counts, m["min"], m["max"], err, alert).max(axis=1)
            out[row_known, j] = score
        return out

    def _state(self) -> Dict[str, Any]:
        return {"features": [None if m is None else {k: m[k] for k in ("values", "min", "max", "deltas")}
                             for m in self.model]}

    def _set_state(self, state: Dict[str, Any]) -> None:
        self.model = [None if m is None else {k: np.asarray(m[k], dtype=np.float64) for k in ("values", "min", "max", "deltas")}
                      for m in state["features"]]
