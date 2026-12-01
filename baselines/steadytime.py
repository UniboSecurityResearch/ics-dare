# Ported from ipal_ids_framework (github.com/ipal-ids/ipal_ids_framework, commit 0d71866), MIT licence, Copyright (c) 2021 FKIE-CAD; see baselines/LICENSE-ipal_ids_framework. Changes: baselines/README.md.
"""SteadyTime (ids/simple/steadytime.py of IPAL).

IPAL's description: "The Steadytime approach detects whether a sensor/actuator remains
static, i.e., does not change its value, for a shorter or longer time than seen during
training. [...] Steadytime takes only process values into account if the number of
distinct values during training is sufficiently small."

Training, per feature with at most ``discrete_threshold`` distinct values: the lengths
(in rows) of the completed runs of each value v (every run but the last one of the
training rows; the first run counts from the first row), their minimum and maximum
[tmin_v, tmax_v] and delta_v = (tmax_v - tmin_v) / 2; a value without a completed run has
no bounds (never alerts). Other features are ignored.

Detection (IPAL), per discrete feature at row r:
* a value never seen in training: alert; the row is skipped by the run counting;
* when the (known) value differs from the previous known value, the run that just ended
  (value v, length L in known rows) is checked: alert if L is outside
  [tmin_v - err_v, tmax_v + err_v], err_v = delta_v * threshold. The alert is raised at
  the row where the run ends (IPAL's "adjust" information, which ipal-extend-alarms uses
  to move it back over the run, is not ported).

Bounded history. IPAL counts runs of any length. Only lengths up to
Lmax_v = floor(tmax_v + err_v) can be valid, so a run seen for Lmax_v + 1 rows is an
alert whatever its true length: history = max_v(Lmax_v) + 1 + unknown_slack rows settle
every decision exactly while those rows hold at most ``unknown_slack`` unknown values of
the feature (more unknown values can hide the start of a run: the run is then counted
from the first known row of the history, a lower bound of IPAL's length).

Score: UNKNOWN_SCORE for an unknown value; at a value change, overshoot / err_v
(1 + overshoot when err_v == 0) with overshoot the distance of L to [tmin_v, tmax_v];
0 otherwise. Score > 1 <=> IPAL's alert. For runs longer than the history the score uses
the length seen in the history (a lower bound).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .base import UNKNOWN_SCORE, Baseline, range_score


class SteadyTime(Baseline):
    kind = "STEADYTIME"
    ipal_name = "SteadyTime"
    DEFAULTS: Dict[str, Any] = {
        "threshold": 1.0,
        "discrete_threshold": 10,
        "adjust": True,  # IPAL: adjustment information for ipal-extend-alarms (not used by the port)
        "unknown_slack": 100,  # port only: extra rows of history for skipped unknown values
    }

    def _fit(self, x: np.ndarray) -> None:
        self.model: List[Optional[Dict[str, np.ndarray]]] = []
        longest = 0
        for j in range(x.shape[1]):
            vals = np.unique(x[:, j])
            if len(vals) > self.settings["discrete_threshold"]:
                self.model.append(None)
                continue
            v = x[:, j]
            starts = np.concatenate([[0], np.flatnonzero(v[1:] != v[:-1]) + 1])
            lengths = np.diff(np.concatenate([starts, [len(v)]]))
            codes = np.searchsorted(vals, v[starts])
            completed = slice(0, len(starts) - 1)  # the last run is still open
            tmin = np.full(len(vals), np.nan)
            tmax = np.full(len(vals), np.nan)
            for c in range(len(vals)):
                runs = lengths[completed][codes[completed] == c]
                if len(runs):
                    tmin[c], tmax[c] = runs.min(), runs.max()
            deltas = (tmax - tmin) / 2
            has = ~np.isnan(tmin)
            if np.any(has):
                lmax = np.floor(tmax[has] + deltas[has] * self.settings["threshold"])
                longest = max(longest, int(lmax.max()))
            self.model.append({"values": vals, "min": tmin, "max": tmax, "deltas": deltas})
        self.history = max(longest, 0) + 1 + int(self.settings["unknown_slack"])

    def _scores(self, xs: np.ndarray, rows: np.ndarray) -> np.ndarray:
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
            vk = v[idx_known]
            new_run = np.concatenate([[True], vk[1:] != vk[:-1]])
            run_start = np.maximum.accumulate(np.where(new_run, np.arange(len(vk)), 0))
            r = rows[row_known]
            i = np.searchsorted(idx_known, r)  # position of r among the known rows
            p = i - 1                           # the previous known row
            ok = p >= 0
            ok[ok] = idx_known[p[ok]] >= r[ok] - h          # inside the history
            ok[ok] = vk[i[ok]] != vk[p[ok]]                 # the value changed: a run ended at p
            score = np.zeros(len(r))
            if np.any(ok):
                pp = p[ok]
                first_in_history = np.searchsorted(idx_known, r[ok] - h)
                length = (pp - np.maximum(run_start[pp], first_in_history) + 1).astype(np.float64)
                code = np.searchsorted(m["values"], vk[pp])
                tmin, tmax = m["min"][code], m["max"][code]
                has = ~np.isnan(tmin)
                err = np.where(has, m["deltas"][code], 0.0) * self.settings["threshold"]
                tmin_, tmax_ = np.where(has, tmin, 0.0), np.where(has, tmax, 0.0)
                valid = (tmin_ - err <= length) & (length <= tmax_ + err)
                alert = has & ~valid
                s = range_score(length, tmin_, tmax_, err, alert)
                score[ok] = np.where(has, s, 0.0)
            out[row_known, j] = score
        return out

    def _state(self) -> Dict[str, Any]:
        feats = []
        for m in self.model:
            if m is None:
                feats.append(None)
                continue
            has = ~np.isnan(m["min"])
            feats.append({"values": m["values"],
                          "time": [[float(a), float(b)] if ok else None for a, b, ok in zip(m["min"], m["max"], has)],
                          "deltas": [float(dl) if ok else None for dl, ok in zip(m["deltas"], has)]})
        return {"features": feats}

    def _set_state(self, state: Dict[str, Any]) -> None:
        self.model = []
        for f in state["features"]:
            if f is None:
                self.model.append(None)
                continue
            tmin = np.array([np.nan if t is None else t[0] for t in f["time"]], dtype=np.float64)
            tmax = np.array([np.nan if t is None else t[1] for t in f["time"]], dtype=np.float64)
            deltas = np.array([np.nan if dl is None else dl for dl in f["deltas"]], dtype=np.float64)
            self.model.append({"values": np.asarray(f["values"], dtype=np.float64), "min": tmin, "max": tmax,
                               "deltas": deltas})
