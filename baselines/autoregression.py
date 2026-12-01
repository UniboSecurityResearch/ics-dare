# Ported from ipal_ids_framework (github.com/ipal-ids/ipal_ids_framework, commit 0d71866), MIT licence, Copyright (c) 2021 FKIE-CAD; see baselines/LICENSE-ipal_ids_framework. Changes: baselines/README.md.
"""Autoregression (ids/autoregression/Autoregression.py of IPAL, "Autoregression and CUSUM").

IPAL marks this detector as deprecated because its AR library (``ar.arsel`` of
github.com/RhysU/ar) does not build with numpy 2; the port reimplements what IPAL uses of
``arsel`` (Burg's method for every order up to ``maxorder``, the order chosen by the
information criterion; see ``burg``) in numpy, without code of that library.

IPAL fits one detector per sensor (setting "sensor"); the port fits one per feature:

* training: the AR model of the first ``firstN`` rows (default 80 %); on the remaining
  rows the residual r_t = x_t + a_1 x_{t-1} + ... + a_p x_{t-p} (the AR polynomial
  [1, a_1, ..., a_p] of arsel) and delta = sum |r_t| / (number of remaining rows);
* detection: cusum_t = max(0, cusum_{t-1} + |r_t| - delta).

IPAL computes the CUSUM but never decides ("# TODO decide on anomaly": its alert is None).
The port adds the decision: alert when the CUSUM exceeds tau, the largest CUSUM over the
remaining (benign, held-out) training rows, the rule GeCo uses for its own CUSUM.

Bounded history. IPAL's CUSUM runs from the start of the stream. The port restarts it
``cusum_window`` (W) rows back: the value equals IPAL's whenever IPAL's CUSUM was 0 at
some point in the last W rows (otherwise it is a lower bound of it); history =
W - 1 + max order. tau is computed with the same window.

Score: cusum / tau (alert <=> > 1); 1 + cusum when tau == 0.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from .base import Baseline, consistent, to_grid, windowed_cusum

# overfit penalties of the criteria of ar::best_model_function that need no empirical
# variance model (CIC, FIC and FSIC are not ported)
_CRITERIA = {
    "AIC": lambda n, p: 2.0 * p / n,
    "GIC": lambda n, p: 3.0 * p / n,
    "BIC": lambda n, p: math.log(n) * p / n,
    "MCC": lambda n, p: 2 * math.log(math.log(n)) * p / n,
    "AICC": lambda n, p: 2 * float(p) / (n - p - 1),
}


def burg(x: np.ndarray, maxorder: int, submean: bool) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], int]:
    """Burg's method (as ar::burg_method with hierarchy) on every row of ``x`` (d, N).

    Returns (mean (d,), sigma2e (d, maxorder + 1), params, maxorder) where params[k] (d, k)
    are the AR(k) coefficients a_1..a_k (the model is [1, a_1, ..., a_k]) and sigma2e[:, k]
    the innovation variance of AR(k); sigma2e[:, 0] is the second moment of the data (its
    variance when ``submean``). At most N - 1 orders can be fitted."""
    x = np.ascontiguousarray(x, dtype=np.float64)  # rows contiguous: pairwise sums along them
    d, n = x.shape
    mean = x.mean(axis=1)
    var = np.mean((x - mean[:, None]) ** 2, axis=1)
    if submean:
        f = x - mean[:, None]
        sigma2e = var
    else:
        f = x.copy()
        sigma2e = var + mean * mean
    maxorder = 0 if n == 0 else min(int(maxorder), n - 1)
    b = f.copy()
    ak = np.zeros((d, maxorder + 1))
    ak[:, 0] = 1.0
    sigmas = [sigma2e]
    params = [np.zeros((d, 0))]
    for kp1 in range(1, maxorder + 1):
        fa = f[:, kp1:]
        bb = b[:, :n - kp1]
        num = np.sum(fa * bb, axis=1)
        den = np.sum(fa * fa, axis=1) + np.sum(bb * bb, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(num == 0, 0.0, -2.0 * num / np.where(num == 0, 1.0, den))
        sigma2e = sigma2e * (1 - mu * mu)
        ak[:, :kp1 + 1] = ak[:, :kp1 + 1] + mu[:, None] * ak[:, kp1::-1]
        sigmas.append(sigma2e)
        params.append(ak[:, 1:kp1 + 1].copy())
        if kp1 < maxorder:
            t1 = fa + mu[:, None] * bb
            t2 = bb + mu[:, None] * fa
            f[:, kp1:] = t1
            b[:, :n - kp1] = t2
    return mean, np.stack(sigmas, axis=1), params, maxorder


def select_order(sigma2e: np.ndarray, n: int, minorder: int, criterion: str) -> int:
    """ar::best_model: the first order in minorder..maxorder (and < n) with the smallest
    log(sigma2e) + penalty(n, order)."""
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion {criterion!r} is not ported ({', '.join(_CRITERIA)})")
    penalty = _CRITERIA[criterion]
    maxorder = len(sigma2e) - 1
    if not 0 <= minorder <= maxorder:
        raise ValueError(f"minorder {minorder} must be in [0, {maxorder}] (too few training rows?)")

    def crit(p):
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.log(sigma2e[p])) + penalty(n, p)

    best, best_val = minorder, crit(minorder)
    p = minorder
    while p + 1 <= maxorder and p + 1 < n:
        p += 1
        value = crit(p)
        if value < best_val:
            best, best_val = p, value
    return best


class Autoregression(Baseline):
    kind = "AUTOREGRESSION"
    ipal_name = "Autoregression"
    DEFAULTS: Dict[str, Any] = {
        "firstN": None,          # rows for the AR fit; None: int(0.8 * rows)
        "subtractMean": False,
        "absrho": True,          # arsel option affecting only its decorrelation time: unused
        "criterion": "BIC",
        "minorder": 1,
        "maxorder": 500,
        "cusum_window": 100,     # port only: rows of the bounded CUSUM
    }

    def _fit(self, x: np.ndarray) -> None:
        n, d = x.shape
        first_n = self.settings["firstN"]
        first_n = int(n * 0.8) if first_n is None else int(first_n)
        if not 1 <= first_n < n:
            raise ValueError(f"firstN={first_n} must leave rows on both sides (training rows: {n})")
        self.first_n = first_n
        submean = bool(self.settings["subtractMean"])
        mean, sigma2e, params, _ = burg(x[:first_n].T, self.settings["maxorder"], submean)
        self.mu = mean
        self.coeffs: List[np.ndarray] = []
        for j in range(d):
            p = select_order(sigma2e[j], first_n, int(self.settings["minorder"]), self.settings["criterion"])
            self.coeffs.append(np.concatenate([[1.0], params[p][j]]))
        held = x[first_n:]
        resid = self._residuals(held)
        self.delta = np.array([np.nansum(np.abs(resid[:, j])) for j in range(d)]) / len(held)
        self.history = int(self.settings["cusum_window"]) - 1 + max(len(a) - 1 for a in self.coeffs)
        s = self._cusum(held)
        self.tau = np.max(s, axis=0) if len(s) else np.zeros(d)

    def _residuals(self, xs: np.ndarray) -> np.ndarray:
        """r_t of every feature, NaN where t < order (L, d)."""
        out = np.full(xs.shape, np.nan)
        for j, a in enumerate(self.coeffs):
            v = xs[:, j] - self.mu[j] if self.settings["subtractMean"] else xs[:, j]
            if len(v) >= len(a):
                out[len(a) - 1:, j] = np.convolve(v, a, mode="valid")
        return out

    def _cusum(self, xs: np.ndarray) -> np.ndarray:
        """The bounded CUSUM (L, d) of every row of ``xs`` (exact for rows >= history)."""
        resid = self._residuals(xs)
        z = np.abs(resid) - self.delta
        z = np.where(np.isnan(z), 0.0, z)  # rows before the first residual: outside every scored window
        return windowed_cusum(z, int(self.settings["cusum_window"]))

    def cusum(self, x, rows) -> np.ndarray:
        """IPAL's CUSUM statistic (unscaled) at ``rows``, bounded as in feature_scores."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if rows.min() < self.history or rows.max() >= len(x):
            raise ValueError(f"rows must be in [history={self.history}, {len(x)})")
        start = int(rows.min()) - self.history
        return self._cusum(to_grid(np.asarray(x)[start:int(rows.max()) + 1]))[rows - start]

    def _scores(self, xs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        s = self._cusum(xs)[rows]
        positive = self.tau > 0
        ratio = np.where(positive, s / np.where(positive, self.tau, 1.0), np.where(s > 0, 1.0 + s, 0.0))
        return consistent(ratio, s > self.tau)

    def _state(self) -> Dict[str, Any]:
        return {"firstN": self.first_n, "mu": self.mu, "delta": self.delta, "tau": self.tau,
                "AR": [list(a) for a in self.coeffs]}

    def _set_state(self, state: Dict[str, Any]) -> None:
        self.first_n = int(state["firstN"])
        self.mu = np.asarray(state["mu"], dtype=np.float64)
        self.delta = np.asarray(state["delta"], dtype=np.float64)
        self.tau = np.asarray(state["tau"], dtype=np.float64)
        self.coeffs = [np.asarray(a, dtype=np.float64) for a in state["AR"]]
