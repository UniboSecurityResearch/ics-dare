"""The interface shared by the IPAL baselines (baselines/README.md) and their common helpers.

New code of this repository (not ported): the detectors themselves are in the modules
minmax, histogram, steadytime, autoregression, geco and isolationforest.

A baseline is fitted on benign standardised rows and then scores rows of any series:

* ``fit(x_train, columns)`` learns IPAL's model from the rows ``x_train`` (n, d);
* ``feature_scores(x, rows)`` returns, for every requested row ``r``, one score >= 0 per
  feature computed ONLY from ``x[r - history : r + 1]`` (``history`` is set by ``fit``).
  IPAL raises an alert for feature j at row r exactly when the score is > 1; a row is an
  IPAL alarm when its largest score is > 1 (instance score "max", threshold 1, window 1).

Every input is first rounded to float32 (the precision at which the attack, evaluation
and attribution code of this repository hand series to the detectors), so a series gives
the same decisions whether it arrives as float32 or float64.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# The smallest score of an alert. Strictly above 1 even after a cast to float32 (whose
# spacing just above 1 is 2**-23), so "score > 1" survives model_errors_numpy's float32.
ALERT_FLOOR = 1.0 + 2.0 ** -20

# Score of a value never seen in training for a discrete feature (Histogram, SteadyTime):
# IPAL alerts on it unconditionally (its likelihood is 1).
UNKNOWN_SCORE = 2.0


def to_grid(x) -> np.ndarray:
    """``x`` as float64 numbers that are exactly float32 values."""
    return np.asarray(np.asarray(x, dtype=np.float32), dtype=np.float64)


def consistent(score, alert) -> np.ndarray:
    """Make ``score > 1`` agree exactly with IPAL's decision ``alert``.

    ``score`` is the graded evidence (an overshoot ratio), ``alert`` the decision computed
    with IPAL's own comparisons. They agree up to floating-point rounding at the border;
    alerts are lifted to at least ALERT_FLOOR and non-alerts capped at 1."""
    score = np.asarray(score, dtype=np.float64)
    return np.where(alert, np.maximum(score, ALERT_FLOOR), np.clip(score, 0.0, 1.0))


def range_score(value, low, high, err, alert) -> np.ndarray:
    """Score of ``value`` against IPAL's range rule ``alert <=> value < low - err or
    high + err < value`` (MinMax on values, Histogram on counts, SteadyTime on durations).

    IPAL's likelihood: overshoot = |(high + low)/2 - value| - (high - low)/2, the distance
    outside [low, high], divided by err. The score is overshoot / err when err > 0 (> 1
    exactly beyond the tolerance), and 1 + overshoot when err == 0 (IPAL then alerts on
    any overshoot; IPAL's own likelihood would be the bare overshoot)."""
    value = np.asarray(value, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    over = np.abs((high + low) * 0.5 - value) - (high - low) * 0.5
    over = np.where((value < low) | (high < value), np.maximum(over, 0.0), 0.0)
    positive = err > 0
    ratio = np.where(positive, over / np.where(positive, err, 1.0), np.where(over > 0, 1.0 + over, 0.0))
    return consistent(ratio, alert)


def windowed_cusum(z: np.ndarray, window: int, cap: Optional[np.ndarray] = None) -> np.ndarray:
    """CUSUM restarted ``window`` rows back: for every row t of ``z`` (L, d),

        S[t] = s_t  with  s_{u-1} = 0,  s_k = min(cap, max(0, s_{k-1} + z[k])),  u = max(0, t - window + 1)

    i.e. IPAL's recursion run from zero over the last ``window`` increments only (fewer at
    the start of ``z``). S[t] depends only on z[t - window + 1 .. t].

    Computed in O(L d) with block scans: the rows are cut into blocks of ``window`` rows;
    the window of row t is the tail of the previous block followed by the head of its
    own block. The tail is evaluated by a backward scan, the head by a forward scan of
    the composed clamp maps s -> min(hi, max(lo, s + a)) (a family closed under
    composition). The result equals the sequential recursion up to floating-point
    rounding (sums are associated differently); ``cap`` None means no upper cap."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("z must be (rows, features)")
    window = int(window)
    if window < 1:
        raise ValueError("window must be >= 1")
    n, d = z.shape
    if n == 0 or d == 0:
        return np.zeros((n, d))
    hi_cap = np.full(d, np.inf) if cap is None else np.broadcast_to(np.asarray(cap, dtype=np.float64), (d,))
    out = np.empty((n, d))
    chunk = max(1, (1 << 22) // n)      # features per pass: about 4M numbers per working array
    for j0 in range(0, d, chunk):
        j1 = min(d, j0 + chunk)
        out[:, j0:j1] = _windowed_cusum_block(z[:, j0:j1], window, hi_cap[j0:j1])
    return out


def _windowed_cusum_block(z: np.ndarray, window: int, hi_cap: np.ndarray) -> np.ndarray:
    n, d = z.shape
    nb = -(-n // window)
    zb = np.zeros((nb * window, d))
    zb[:n] = z
    zb = zb.reshape(nb, window, d)

    # Backward scan: tail[b, o] = the CUSUM started at 0 before offset o of block b and run to
    # the block's end; tail[b, window] = 0 (empty tail). The map Q_o = Q_{o+1} o m_o, with
    # m_o(s) = clamp(s + z_o, 0, cap), is kept as s -> clamp(s + a, lo, hi).
    tail = np.zeros((nb, window + 1, d))
    a = np.zeros((nb, d))
    lo = np.full((nb, d), -np.inf)
    hi = np.full((nb, d), np.inf)
    for o in range(window - 1, -1, -1):
        new_lo = np.minimum(np.maximum(a, lo), hi)                  # Q_{o+1}(0)
        new_hi = np.minimum(np.maximum(hi_cap + a, lo), hi)         # Q_{o+1}(cap)
        a = zb[:, o] + a
        lo, hi = new_lo, new_hi
        tail[:, o] = np.minimum(np.maximum(a, lo), hi)

    # Forward scan: the head map P_o = m_o o P_{o-1} of block b applied to the tail of block
    # b-1 that starts at offset o+1 (row t = b*window + o; its window starts at t-window+1).
    # The result overwrites zb[:, o] once z_o has been used.
    a = np.zeros((nb, d))
    lo = np.full((nb, d), -np.inf)
    hi = np.full((nb, d), np.inf)
    s0 = np.zeros((nb, d))
    for o in range(window):
        zo = zb[:, o]
        a = a + zo
        lo = np.minimum(np.maximum(lo + zo, 0.0), hi_cap)
        hi = np.minimum(np.maximum(hi + zo, 0.0), hi_cap)
        s0[1:] = tail[:-1, o + 1]
        zb[:, o] = np.minimum(np.maximum(s0 + a, lo), hi)
    return zb.reshape(nb * window, d)[:n]


def cusum_ipal(increment_abs: np.ndarray, drift, eps: float = 0.0, cap=None) -> np.ndarray:
    """IPAL's own sequential CUSUM over the rows of ``increment_abs`` (L, d), with IPAL's
    operation order: s = max(s + |e| - drift - eps, 0), then s = min(s, cap). Returns s
    after every row. Used at training time (thresholds, window choice)."""
    e = np.asarray(increment_abs, dtype=np.float64)
    drift = np.asarray(drift, dtype=np.float64)
    s = np.zeros(e.shape[1])
    out = np.empty_like(e)
    for t in range(len(e)):
        s = np.maximum(s + e[t] - drift - eps, 0.0)
        if cap is not None:
            s = np.minimum(s, cap)
        out[t] = s
    return out


def longest_positive_run(s: np.ndarray) -> int:
    """Longest run of consecutive rows with s > 0 in any column of ``s`` (L, d)."""
    s = np.asarray(s)
    if s.size == 0:
        return 0
    pos = s > 0
    best = 0
    for j in range(pos.shape[1]):
        p = np.concatenate([[False], pos[:, j], [False]]).astype(np.int8)
        edges = np.flatnonzero(np.diff(p))
        if len(edges):
            best = max(best, int(np.max(edges[1::2] - edges[0::2])))
    return best


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        if not np.isfinite(value):
            raise ValueError(f"non-finite number {value} in a baseline model")
        return value
    return obj


class Baseline:
    """A detector of the IPAL framework on this repository's standardised series."""

    kind: str = ""
    ipal_name: str = ""
    DEFAULTS: Dict[str, Any] = {}

    def __init__(self, **settings):
        unknown = sorted(set(settings) - set(self.DEFAULTS))
        if unknown:
            raise ValueError(f"{self.kind}: unknown settings {unknown}; valid settings: {sorted(self.DEFAULTS)}")
        self.settings: Dict[str, Any] = copy.deepcopy(self.DEFAULTS)
        self.settings.update(copy.deepcopy(settings))
        self.history: Optional[int] = None
        self.columns: Optional[List[str]] = None

    def __repr__(self):
        return f"{type(self).__name__}(history={self.history}, features={None if self.columns is None else len(self.columns)})"

    # ------------------------------------------------------------------ to implement
    def _fit(self, x: np.ndarray) -> None:
        raise NotImplementedError

    def _scores(self, xs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Scores (len(rows), d) of ``rows`` of ``xs`` (float64 on the float32 grid), every
        row >= history; each from xs[r - history : r + 1] only."""
        raise NotImplementedError

    def _state(self) -> Dict[str, Any]:
        raise NotImplementedError

    def _set_state(self, state: Dict[str, Any]) -> None:
        raise NotImplementedError

    def _save_files(self, path_prefix: str) -> None:
        """Files next to the .json (Isolation Forest: the .pkl)."""

    def _load_files(self, path_prefix: str) -> None:
        pass

    # ------------------------------------------------------------------ interface
    @property
    def fitted(self) -> bool:
        return self.history is not None and self.columns is not None

    def fit(self, x_train, columns: Optional[Sequence[str]] = None) -> "Baseline":
        """Learn the model from benign standardised rows ``x_train`` (n, d)."""
        x = to_grid(x_train)
        if x.ndim != 2 or len(x) == 0:
            raise ValueError(f"x_train must be a non-empty (rows, features) array, got shape {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("x_train contains NaN or infinite values")
        if columns is None:
            columns = [f"feature_{j}" for j in range(x.shape[1])]
        columns = [str(c) for c in columns]
        if len(columns) != x.shape[1]:
            raise ValueError(f"{len(columns)} column names for {x.shape[1]} features")
        self.columns = columns
        self.history = None
        self._fit(x)
        if self.history is None or int(self.history) < 0:
            raise RuntimeError("fit did not set a finite history")
        self.history = int(self.history)
        return self

    def feature_scores(self, x, rows) -> np.ndarray:
        """Per-feature scores (len(rows), d), float >= 0, of the rows ``rows`` of the series
        ``x`` (n, d): the score of feature j at row r is computed from x[r - history : r + 1]
        only, every row r >= history. IPAL alerts on feature j at row r <=> score > 1."""
        if not self.fitted:
            raise RuntimeError(f"{self.kind}: fit or load the baseline first")
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != len(self.columns):
            raise ValueError(f"{self.kind}: expected a series (rows, {len(self.columns)}), got shape {x.shape}")
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        d = len(self.columns)
        if rows.size == 0:
            return np.zeros((0, d))
        if rows.min() < self.history or rows.max() >= len(x):
            raise ValueError(f"{self.kind}: rows must be in [history={self.history}, {len(x)}), "
                             f"got [{rows.min()}, {rows.max()}]")
        start = int(rows.min()) - self.history
        stop = int(rows.max()) + 1
        xs = to_grid(x[start:stop])
        if not np.all(np.isfinite(xs)):
            raise ValueError(f"{self.kind}: the series contains NaN or infinite values")
        out = self._scores(xs, rows - start)
        out = np.asarray(out, dtype=np.float64)
        assert out.shape == (len(rows), d), out.shape
        return out

    def instance_scores(self, x, rows) -> np.ndarray:
        """The row score of IPAL's alarm: the largest feature score (alarm <=> > 1)."""
        return self.feature_scores(x, rows).max(axis=1)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        if not self.fitted:
            raise RuntimeError(f"{self.kind}: nothing to save, the baseline is not fitted")
        return _jsonable({"kind": self.kind, "ipal_name": self.ipal_name, "settings": self.settings,
                          "history": int(self.history), "columns": list(self.columns), "state": self._state()})

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Baseline":
        from . import BASELINES
        kind = d.get("kind")
        if kind not in BASELINES:
            raise ValueError(f"unknown baseline kind {kind!r} ({', '.join(BASELINES)})")
        klass = BASELINES[kind]
        if cls is not Baseline and not issubclass(klass, cls):
            raise ValueError(f"{cls.__name__}.from_dict got a {kind} model")
        obj = klass(**d.get("settings", {}))
        obj.columns = [str(c) for c in d["columns"]]
        obj._set_state(d["state"])
        obj.history = int(d["history"])
        return obj

    def save(self, path_prefix: str, extra: Optional[Dict[str, Any]] = None) -> str:
        """Write ``path_prefix + ".json"`` with to_dict() under "baseline" (and the keys of
        ``extra`` at the top level), plus the files of the detector (.pkl). Returns the
        path of the .json."""
        record = _jsonable(dict(extra or {}))
        record["baseline"] = self.to_dict()
        folder = os.path.dirname(os.path.abspath(path_prefix))
        os.makedirs(folder, exist_ok=True)
        self._save_files(path_prefix)
        path = path_prefix + ".json"
        tmp = path + ".tmp"
        with open(tmp, "w") as fd:
            json.dump(record, fd, indent=1, allow_nan=False)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path_prefix: str) -> "Baseline":
        """The baseline saved at ``path_prefix`` (.json, and .pkl for Isolation Forest)."""
        with open(path_prefix + ".json") as fd:
            record = json.load(fd)
        if "baseline" not in record:
            raise ValueError(f"{path_prefix}.json has no 'baseline' key: not a model of main_train_baseline.py")
        obj = cls.from_dict(record["baseline"])
        obj._load_files(path_prefix)
        return obj
