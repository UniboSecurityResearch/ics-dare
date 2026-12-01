# Ported from ipal_ids_framework (github.com/ipal-ids/ipal_ids_framework, commit 0d71866), MIT licence, Copyright (c) 2021 FKIE-CAD; see baselines/LICENSE-ipal_ids_framework. Changes: baselines/README.md.
"""GeCo (ids/geco/geco.py and ids/geco/equations.py of IPAL).

IPAL's description: "The Generalizable and Comprehensible (GeCo) IDS returns whether a
sensor's/actuator's current value exceeds a threshold of deviation from predicted data
over time observed in the training data and raises an alarm if any observation falls
outside that range. The predictions of the data are based on expected correlations with
other sensor/actuator data." (IPAL: implementation of "GeCos Replacing Experts:
Generalizable and Comprehensible Industrial Intrusion Detection", USENIX Security 2025.)

Training (equation search), for every target sensor t, over every equation and every
combination c of up to ``max_formel_length`` other sensors, in IPAL's order:

    Sum:      x_t[k] = p_0 x_t[k-1] + p_1 x_c1[k-1] + ... + p_r x_cr[k-1] + p_{r+1}
    Product:  x_t[k] = P_0 x_t[k-1] + P_1 x_c1[k-1] * ... * x_cr[k-1] + P_2   (r >= 2)

the parameters are fitted by least squares on the first 80 % of the training pairs; the
equation with the smallest mean squared error over all pairs is kept (first one on ties).
With its errors e: drift = mean|e| + std(e) and threshold = the largest CUSUM
max(0, s + |e| - drift) over the training pairs.

Detection: s_t = min(cap, max(0, s_t + |prediction - x_t| - drift - 1e-10)), cap =
threshold * threshold_factor + drift * cusum_factor + 1e-10; IPAL alerts on t when
s_t > threshold * threshold_factor.

Search. IPAL fits each candidate with scipy.optimize.curve_fit (Levenberg-Marquardt from
the default parameters). Both equations are linear in their parameters, so curve_fit
converges to the least-squares solution, which the default ``solver="lstsq"`` computes in
closed form from Gram matrices (the solution closest to IPAL's starting point when the
regressors are collinear): minutes instead of days on SWaT. ``solver="curve_fit"`` runs
IPAL's curve_fit candidate by candidate (slow). The Product of one sensor is the Sum of
that sensor (IPAL fits it twice); the port fits it once, as a Sum.

Bounded history. IPAL's CUSUM runs from the start of the stream; the port restarts it
``cusum_window`` (W) rows back, which equals IPAL's value whenever IPAL's CUSUM was 0 at
some point in the last W rows (otherwise it is a lower bound: the port may miss an alert
of IPAL during a deviation longer than W rows, never add one). By default W is the
longest run of positive CUSUM values on the training series (so that the bounded CUSUM
equals IPAL's on every training row), raised to at least 100 and capped at 1000 rows;
history = W (the equations read the previous row).

Score: s_t / (threshold * threshold_factor) (> 1 <=> IPAL's alert), 1 + s_t when that
level is 0; 0 for ignored sensors.
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional

import numpy as np

from .base import Baseline, consistent, cusum_ipal, longest_positive_run, windowed_cusum

EPS = 0.0000000001  # IPAL's _EPS
AUTO_WINDOW = (100, 1000)  # bounds of the automatic cusum_window
_RCOND = 1e-12      # relative cut of the singular values of the normal equations


def eq_calc(name: str, X: List[np.ndarray], P) -> np.ndarray:
    """IPAL's equations[...].calc with its operation order (X[0] is the target)."""
    if name == "Sum":
        acc = 0
        for x, p in zip(X, P[:-1]):
            acc = acc + x * p
        return acc + P[-1]
    if name == "Product":
        prod = 1
        for x in X[1:]:
            prod = prod * x
        return P[0] * X[0] + P[1] * prod + P[2]
    raise ValueError(f"unknown equation {name!r}")


def eq_default_parameters(name: str, n_vars: int) -> List[float]:
    if name == "Sum":
        return [1.0] + [0.0] * (n_vars - 1) + [0.0]
    return [1.0, 1.0, 0.0]


def _combinations(m: int, r: int) -> np.ndarray:
    """itertools.combinations(range(m), r) as an array (K, r), in its order."""
    if r == 0:
        return np.zeros((1, 0), dtype=np.int64)
    return np.array(list(itertools.combinations(range(m), r)), dtype=np.int64).reshape(-1, r)


def _pinv_solve(G: np.ndarray, rhs: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """Least-squares solutions of the normal equations G p = rhs (batched (K, q, q)): the
    one closest to p0 when G is singular (a Gauss-Newton step from p0)."""
    u, s, vt = np.linalg.svd(G)
    cut = _RCOND * s[..., :1]
    s_inv = np.where(s > cut, 1.0 / np.where(s > cut, s, 1.0), 0.0)
    resid = rhs - np.einsum("kij,kj->ki", G, p0)
    step = np.einsum("kji,kj->ki", vt, s_inv * np.einsum("kji,kj->ki", u, resid))
    return p0 + step


def _mse(p: np.ndarray, G_all: np.ndarray, b_all: np.ndarray, yy: float, n: int) -> np.ndarray:
    """Mean squared error over all pairs from the Gram matrices: (yy - 2 p.b + p'Gp) / n."""
    quad = np.einsum("ki,kij,kj->k", p, G_all, p)
    return (yy - 2.0 * np.einsum("ki,ki->k", p, b_all) + quad) / n


class GeCo(Baseline):
    kind = "GECO"
    ipal_name = "GeCo"
    DEFAULTS: Dict[str, Any] = {
        "ignore": [],
        "max_formel_length": 3,
        "threshold_factor": 1.1,
        "cusum_factor": 2,
        "cusum_window": None,      # port only: W; None = longest training CUSUM excursion in [100, 1000]
        "solver": "lstsq",         # port only: "lstsq" (closed form) or "curve_fit" (IPAL's)
        "batch": 64,               # port only: Product combinations per matrix product
    }

    # ------------------------------------------------------------------ training
    def _fit(self, x: np.ndarray) -> None:
        ignore = set(self.settings["ignore"] or [])
        unknown = ignore - set(self.columns)
        if unknown:
            raise ValueError(f"ignore: unknown features {sorted(unknown)}")
        self.sensors = [c for c in self.columns if c not in ignore]
        self.sensor_idx = np.array([self.columns.index(c) for c in self.sensors], dtype=np.int64)
        X = x[:, self.sensor_idx]
        n, m = X.shape
        if n < 3 or m < 1:
            raise ValueError("GeCo needs at least 3 training rows and one sensor")
        length = int(self.settings["max_formel_length"])
        if m - 1 < length:  # IPAL lowers it with a warning
            length = m - 1
        self.formel_length = length
        if self.settings["solver"] == "lstsq":
            found = self._search_lstsq(X, length)
        elif self.settings["solver"] == "curve_fit":
            found = self._search_curve_fit(X, length)
        else:
            raise ValueError(f"solver must be 'lstsq' or 'curve_fit', got {self.settings['solver']!r}")

        # drift and threshold of the chosen equations (IPAL's _system_identification)
        xl, y = X[:-1], X[1:]
        self.ci: List[Optional[Dict[str, Any]]] = []
        errors = np.zeros((n - 1, m))
        for t in range(m):
            f = found[t]
            if f is None:
                self.ci.append(None)
                continue
            est = eq_calc(f["equation"], [xl[:, k] for k in f["combination"]], f["parameters"])
            e = est - y[:, t]
            errors[:, t] = e
            self.ci.append({"equation": f["equation"], "combination": list(f["combination"]),
                            "parameters": [float(p) for p in f["parameters"]],
                            "error": float(np.mean(e ** 2)),
                            "drift": float(np.mean(np.abs(e)) + np.std(e))})
        drift = np.array([c["drift"] if c else 0.0 for c in self.ci])
        s = cusum_ipal(np.abs(errors), drift)
        for t, c in enumerate(self.ci):
            if c is not None:
                c["threshold"] = float(np.max(s[:, t])) if len(s) else 0.0
        self._derive()
        live = cusum_ipal(np.abs(errors), self.drift, EPS, self.cap)  # IPAL's live CUSUM on training
        live[:, ~self.active] = 0.0
        self.train_excursion = longest_positive_run(live)
        window = self.settings["cusum_window"]
        if window is None:
            window = min(max(AUTO_WINDOW[0], self.train_excursion), AUTO_WINDOW[1])
        self.window = int(window)
        if self.window < 1:
            raise ValueError("cusum_window must be >= 1")
        self.history = self.window

    def _derive(self) -> None:
        self.active = np.array([c is not None for c in self.ci], dtype=bool)
        self.drift = np.array([c["drift"] if c else 0.0 for c in self.ci])
        threshold = np.array([c["threshold"] if c else 0.0 for c in self.ci])
        tf, cf = self.settings["threshold_factor"], self.settings["cusum_factor"]
        self.level = threshold * tf                                   # alert when s > level
        self.cap = threshold * tf + self.drift * cf + EPS

    def _search_lstsq(self, X: np.ndarray, length: int) -> List[Optional[Dict[str, Any]]]:
        n, m = X.shape
        xl, y = X[:-1], X[1:]
        npairs = n - 1
        split = int(0.8 * npairs)
        if split < 1:
            raise ValueError("too few training rows for GeCo's 80 % fit")
        A = np.hstack([xl, np.ones((npairs, 1))])          # regressors and the constant (column m)
        G_fit = A[:split].T @ A[:split]
        B_fit = A[:split].T @ y[:split]                     # (m + 1, m)
        G_all = G_fit + A[split:].T @ A[split:]
        B_all = B_fit + A[split:].T @ y[split:]
        yy = np.sum(y * y, axis=0)

        # candidates per target in IPAL's order: Sum r = 0..L, then Product r = 2..L
        cands: List[List[np.ndarray]] = [[] for _ in range(m)]
        meta: List[List[tuple]] = [[] for _ in range(m)]
        for r in range(0, length + 1):
            combs = _combinations(m, r)
            for t in range(m):
                c = combs[~np.any(combs == t, axis=1)]
                if len(c) == 0:
                    continue
                idx = np.hstack([np.full((len(c), 1), t), c, np.full((len(c), 1), m)])
                Gs = G_fit[idx[:, :, None], idx[:, None, :]]
                p0 = np.tile(np.array(eq_default_parameters("Sum", r + 1)), (len(c), 1))
                p = _pinv_solve(Gs, B_fit[idx, t], p0)
                cands[t].append(_mse(p, G_all[idx[:, :, None], idx[:, None, :]], B_all[idx, t], yy[t], npairs))
                meta[t].append(("Sum", c, p))
        batch = max(1, int(self.settings["batch"]))
        for r in range(2, length + 1):
            combs = _combinations(m, r)
            k = len(combs)
            za_fit = np.empty((k, m + 1))
            zy_fit = np.empty((k, m))
            zz_fit = np.empty(k)
            za_all, zy_all, zz_all = np.empty_like(za_fit), np.empty_like(zy_fit), np.empty_like(zz_fit)
            for b0 in range(0, k, batch):
                cb = combs[b0:b0 + batch]
                z = np.ones((npairs, len(cb)))
                for q in range(r):
                    z = z * xl[:, cb[:, q]]
                za_fit[b0:b0 + len(cb)] = z[:split].T @ A[:split]
                zy_fit[b0:b0 + len(cb)] = z[:split].T @ y[:split]
                zz_fit[b0:b0 + len(cb)] = np.sum(z[:split] ** 2, axis=0)
                za_all[b0:b0 + len(cb)] = za_fit[b0:b0 + len(cb)] + z[split:].T @ A[split:]
                zy_all[b0:b0 + len(cb)] = zy_fit[b0:b0 + len(cb)] + z[split:].T @ y[split:]
                zz_all[b0:b0 + len(cb)] = zz_fit[b0:b0 + len(cb)] + np.sum(z[split:] ** 2, axis=0)
            for t in range(m):
                sel = ~np.any(combs == t, axis=1)
                if not np.any(sel):
                    continue
                c = combs[sel]

                def system(G, B, za, zy, zz):
                    gs = np.empty((len(c), 3, 3))
                    gs[:, 0, 0] = G[t, t]
                    gs[:, 0, 1] = gs[:, 1, 0] = za[sel, t]
                    gs[:, 0, 2] = gs[:, 2, 0] = G[t, m]
                    gs[:, 1, 1] = zz[sel]
                    gs[:, 1, 2] = gs[:, 2, 1] = za[sel, m]
                    gs[:, 2, 2] = G[m, m]
                    bs = np.stack([np.full(len(c), B[t, t]), zy[sel, t], np.full(len(c), B[m, t])], axis=1)
                    return gs, bs

                gs, bs = system(G_fit, B_fit, za_fit, zy_fit, zz_fit)
                p0 = np.tile(np.array(eq_default_parameters("Product", r + 1)), (len(c), 1))
                p = _pinv_solve(gs, bs, p0)
                ga, ba = system(G_all, B_all, za_all, zy_all, zz_all)
                cands[t].append(_mse(p, ga, ba, yy[t], npairs))
                meta[t].append(("Product", c, p))

        found: List[Optional[Dict[str, Any]]] = []
        for t in range(m):
            if not cands[t]:
                found.append(None)
                continue
            mses = np.concatenate(cands[t])
            mses = np.where(np.isfinite(mses), mses, np.inf)
            best = int(np.argmin(mses))  # first minimum: IPAL keeps a candidate only if strictly better
            for name, c, p in meta[t]:
                if best < len(c):
                    found.append({"equation": name, "combination": [t] + [int(v) for v in c[best]],
                                  "parameters": p[best]})
                    break
                best -= len(c)
        return found

    def _search_curve_fit(self, X: np.ndarray, length: int) -> List[Optional[Dict[str, Any]]]:
        """IPAL's search candidate by candidate with scipy's curve_fit (slow)."""
        from scipy.optimize import curve_fit
        n, m = X.shape
        found: List[Optional[Dict[str, Any]]] = [None] * m
        best_err = [None] * m
        y_all = X[1:]
        split = int(0.8 * (n - 1))
        for t in range(m):
            for name in ("Sum", "Product"):
                for r in range(0, length + 1):
                    for c in itertools.combinations(range(m), r):
                        if t in c or (name == "Product" and r < 2):
                            continue  # Product with one sensor = Sum (fitted there)
                        comb = (t,) + c
                        x_data = np.array([X[:-1, k] for k in comb])
                        y = y_all[:, t]
                        try:
                            p, _ = curve_fit(lambda xd, *P: eq_calc(name, list(xd), P), x_data[:, :split], y[:split],
                                             p0=eq_default_parameters(name, len(comb)))
                        except RuntimeError:
                            continue
                        err = float(np.mean((eq_calc(name, list(x_data), p) - y) ** 2))
                        if best_err[t] is None or err < best_err[t]:
                            best_err[t] = err
                            found[t] = {"equation": name, "combination": list(comb), "parameters": p}
        return found

    # ------------------------------------------------------------------ detection
    def _increments(self, xs: np.ndarray) -> np.ndarray:
        """|prediction - value| - drift - EPS for rows 1.. of xs, (L - 1, sensors)."""
        X = xs[:, self.sensor_idx]
        xl, y = X[:-1], X[1:]
        z = np.zeros(y.shape)
        for t, c in enumerate(self.ci):
            if c is None:
                continue
            est = eq_calc(c["equation"], [xl[:, k] for k in c["combination"]], c["parameters"])
            z[:, t] = np.abs(est - y[:, t]) - c["drift"] - EPS
        return z

    def cusum(self, x, rows) -> np.ndarray:
        """The bounded CUSUM (rows, sensors) at ``rows`` (unscaled), as in feature_scores."""
        from .base import to_grid
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if rows.min() < self.history or rows.max() >= len(x):
            raise ValueError(f"rows must be in [history={self.history}, {len(x)})")
        start = int(rows.min()) - self.history
        xs = to_grid(np.asarray(x)[start:int(rows.max()) + 1])
        s = windowed_cusum(self._increments(xs), self.window, self.cap)
        return s[rows - start - 1]

    def _scores(self, xs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        s = windowed_cusum(self._increments(xs), self.window, self.cap)[rows - 1]   # row r: increment r - 1
        positive = self.level > 0
        ratio = np.where(positive, s / np.where(positive, self.level, 1.0), np.where(s > 0, 1.0 + s, 0.0))
        score = consistent(ratio, s > self.level)
        score[:, ~self.active] = 0.0
        out = np.zeros((len(rows), xs.shape[1]))
        out[:, self.sensor_idx] = score
        return out

    # ------------------------------------------------------------------ persistence
    def _state(self) -> Dict[str, Any]:
        ci = {}
        for t, c in enumerate(self.ci):
            if c is None:
                continue
            ci[self.sensors[t]] = {"equation": c["equation"],
                                   "combination": [self.sensors[k] for k in c["combination"]],
                                   "parameters": c["parameters"], "error": c["error"],
                                   "drift": c["drift"], "threshold": c["threshold"]}
        return {"CI": ci, "sensors": self.sensors, "cusum_window": self.window,
                "longest_training_excursion": self.train_excursion, "max_formel_length_used": self.formel_length}

    def _set_state(self, state: Dict[str, Any]) -> None:
        self.sensors = list(state["sensors"])
        self.sensor_idx = np.array([self.columns.index(c) for c in self.sensors], dtype=np.int64)
        self.window = int(state["cusum_window"])
        self.train_excursion = int(state.get("longest_training_excursion", 0))
        self.formel_length = int(state["max_formel_length_used"])
        pos = {name: k for k, name in enumerate(self.sensors)}
        self.ci = []
        for name in self.sensors:
            c = state["CI"].get(name)
            if c is None:
                self.ci.append(None)
                continue
            self.ci.append({"equation": c["equation"], "combination": [pos[s] for s in c["combination"]],
                            "parameters": [float(p) for p in c["parameters"]], "error": float(c["error"]),
                            "drift": float(c["drift"]), "threshold": float(c["threshold"])})
        self._derive()
