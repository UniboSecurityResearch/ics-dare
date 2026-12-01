# Ported from ipal_ids_framework (github.com/ipal-ids/ipal_ids_framework, commit 0d71866), MIT licence, Copyright (c) 2021 FKIE-CAD; see baselines/LICENSE-ipal_ids_framework. Changes: baselines/README.md.
"""MinMax (ids/simple/minmax.py of IPAL).

IPAL's description: "The MinMax detects whether a sensor's/actuator's current value exceeds
the range observed in the training data and raises an alarm if any observation falls
outside that range. [...] we assume that an industrial system exhibits a class of values
inside defined minimum and maximum limits."

Training: per feature the minimum, the maximum and delta = (max - min) / 2; delta = 0 for
a feature with at most ``discrete_threshold`` distinct training values. Detection: with
err = delta * threshold, IPAL alerts on feature j when value < min - err or max + err <
value. Stateless: history 0.

Score: overshoot / err outside [min, max] (overshoot = distance to the range), so that
score > 1 <=> IPAL's alert; 1 + overshoot when err == 0 (discrete features), where IPAL
alerts on any overshoot.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .base import Baseline, range_score


class MinMax(Baseline):
    kind = "MINMAX"
    ipal_name = "MinMax"
    DEFAULTS: Dict[str, Any] = {"threshold": 1.0, "discrete_threshold": 10}

    def _fit(self, x: np.ndarray) -> None:
        self.mins = x.min(axis=0)
        self.maxs = x.max(axis=0)
        self.deltas = (self.maxs - self.mins) / 2
        for j in range(x.shape[1]):
            if len(np.unique(x[:, j])) <= self.settings["discrete_threshold"]:
                self.deltas[j] = 0.0  # no tolerance for discrete process values
        self.history = 0

    def _scores(self, xs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        value = xs[rows]
        err = self.deltas * self.settings["threshold"]
        alert = (value < self.mins - err) | (self.maxs + err < value)
        return range_score(value, self.mins, self.maxs, err, alert)

    def _state(self) -> Dict[str, Any]:
        return {"mins": self.mins, "maxs": self.maxs, "deltas": self.deltas}

    def _set_state(self, state: Dict[str, Any]) -> None:
        self.mins = np.asarray(state["mins"], dtype=np.float64)
        self.maxs = np.asarray(state["maxs"], dtype=np.float64)
        self.deltas = np.asarray(state["deltas"], dtype=np.float64)
