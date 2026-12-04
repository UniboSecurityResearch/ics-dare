# generate_subsets and estimate_m are ported to NumPy from ShaTS
# (https://github.com/CyberDataLab/ShaTS, commit 56f1e6b, src/shats/utils.py),
# Copyright (c) 2025 CyberDataLab, MIT License (attribution/README.md); the estimator
# follows FastShaTS of the same file.
"""ShaTS: Shapley values of groups of a time window (Franco de la Peña, Perales Gómez,
Fernández Maimó, "ShaTS: A Shapley-based Explainability Method for Time Series
Artificial Intelligence Models applied to Anomaly Detection in Industrial Internet of
Things", arXiv 2506.01450, 2025). Its detector, a stacked bidirectional LSTM classifier, is
detector/bilstm.py.

The method (SHATS in main_attribution.py): one group per feature (all its rows of the
window: the paper's "sensor/actuator" grouping), coalitions sampled by ShaTS's stratified
scheme with m = 20 |G| (the paper), and v(S) = the mean output of the detector over the
background windows with the groups of S taken from them (their eq. 10). The paper's
background is 500 windows of the training data (``--shats-background``, 100 by default
here for time); its explained output is the classifier's probability of an attack.

On the detectors of this repository:
  * the classifier of ShaTS (BILSTM): its probability, exactly the paper's setting;
  * a detector with an anomaly score: CondAttr's wrapper p = sigmoid(5 (score - theta))
    (attribution/condattr.py, ``anomaly_probability``), theta its threshold, or the raw
    score (``--shapley-output score``);
  * a forecaster: its score also depends on the observed row, outside its input window,
    so a feature's group is its column in the window AND in the observed row (the
    "context"). Replacing it only in the window would leave the manipulated observed row
    in place: the forecaster would predict a normal value, its error would grow, and the
    manipulated feature would get a negative contribution.
Negative values are set to 0 (contributions to the anomaly), as CondAttr does.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------- coalitions
def _num_subsets(total_groups: int, wanted: int, size: int) -> int:
    num = math.floor(wanted * (size + 1) ** (2 / 3) / sum((k + 1) ** (2 / 3) for k in range(total_groups)))
    num = min(num, math.comb(total_groups - 1, size))
    return max(num, 1)


def generate_subsets(total_groups: int, wanted: int, rng: np.random.Generator):
    """ShaTS's stratified coalitions: for every group g and size s, about
    wanted (s+1)^(2/3) / sum_k (k+1)^(2/3) subsets S of size s without g, paired with
    S + {g}; subsets are shared between groups. Returns ({(g, s): (with, without)}, all
    distinct subsets). A subset lists the groups REPLACED by the background."""
    all_subsets: List[set] = [set() for _ in range(total_groups + 1)]
    pairs = {}
    for group in range(total_groups):
        others = [k for k in range(total_groups) if k != group]
        for size in range(total_groups):
            n = _num_subsets(total_groups, wanted, size)
            without = [s for s in all_subsets[size] if group not in s]
            with_ = [tuple(sorted(s + (group,))) for s in without]
            # the subsets whose pair already exists come last (ShaTS's ordering)
            order = sorted(range(len(without)), key=lambda i: with_[i] in all_subsets[size + 1])
            without, with_ = [without[i] for i in order], [with_[i] for i in order]
            while len(without) < n:
                s = tuple(sorted(rng.choice(others, size=size, replace=False).tolist())) if size else ()
                w = tuple(sorted(s + (group,)))
                if s not in all_subsets[size]:
                    all_subsets[size].add(s)
                    without.append(s)
                    with_.append(w)
                if w not in all_subsets[size + 1]:
                    all_subsets[size + 1].add(w)
            with_, without = with_[:n], without[:n]
            for w in with_:
                all_subsets[size + 1].add(w)
            pairs[(group, size)] = (with_, without)
    return pairs, [s for level in all_subsets for s in level]


def estimate_m(total_groups: int, desired: int, rng_seed: int = 0) -> int:
    """ShaTS's m (the ``wanted`` of generate_subsets) that gives about ``desired`` distinct
    subsets: a line fitted to the counts of a grid of m."""
    limit = round(2 * sum((i + 1) ** (2 / 3) for i in range(total_groups)) / total_groups ** (2 / 3))
    if desired <= limit:
        return limit
    step = max((limit ** 2 - limit) // 20, 1)
    xs = np.arange(limit, limit ** 2, step)
    ys = np.array([len(generate_subsets(total_groups, int(v), np.random.default_rng(rng_seed))[1]) for v in xs])
    if len(xs) < 2 or np.ptp(xs) == 0:
        return limit
    slope, intercept = np.polyfit(xs, ys, 1)
    m = (desired - intercept) / slope if slope else limit
    return limit if not np.isfinite(m) or m < 0 else int(round(m))


_M_CACHE: Dict[Tuple[int, int], int] = {}


def cached_m(total_groups: int, desired: int) -> int:
    key = (int(total_groups), int(desired))
    if key not in _M_CACHE:
        _M_CACHE[key] = estimate_m(*key)
    return _M_CACHE[key]


def group_shapley(value_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, support: np.ndarray,
                  groups: Sequence[Sequence[int]], wanted: int, rng: np.random.Generator,
                  batch: int = 8192) -> np.ndarray:
    """Shapley values (G,) of the feature groups of the window ``x`` (L, d) for
    ``value_fn`` ((n, L, d) -> (n,)), FastShaTS's estimator: v(S) is the mean of value_fn
    over the K ``support`` windows (K, L, d) with the groups of S taken from them, and
    phi_g = sum over sizes s of 1/G * mean over the sampled pairs (v(S) - v(S + {g}))."""
    G = len(groups)
    pairs, subsets = generate_subsets(G, wanted, rng)
    index = {s: i for i, s in enumerate(subsets)}
    K = len(support)
    cols = [np.asarray(g, dtype=np.int64) for g in groups]
    values = np.empty(len(subsets))
    per = max(1, batch // K)
    for start in range(0, len(subsets), per):
        chunk = subsets[start:start + per]
        windows = np.repeat(np.repeat(x[None], K, axis=0)[None], len(chunk), axis=0)  # (c, K, L, d)
        for c, s in enumerate(chunk):
            for g in s:
                windows[c][:, :, cols[g]] = support[:, :, cols[g]]
        out = np.asarray(value_fn(windows.reshape((-1,) + x.shape)), dtype=np.float64)
        values[start:start + len(chunk)] = out.reshape(len(chunk), K).mean(axis=1)
    phi = np.zeros(G)
    for (g, size), (with_, without) in pairs.items():
        diff = [values[index[wo]] - values[index[wi]] for wi, wo in zip(with_, without)]
        phi[g] += np.mean(diff) / G
    return phi


# --------------------------------------------------------------------- on a detector
def value_function(explainer) -> Callable[[np.ndarray], np.ndarray]:
    """(n, C, d) contexts -> what ShaTS explains: the probability of a classifier, else
    the anomaly probability (or, with ``explainer.shapley_output == "score"``, the score)."""
    if explainer.classifier:
        return lambda ctx: explainer.context_score(ctx)
    if explainer.theta is None and explainer.shapley_output != "score":
        raise ValueError("SHATS and CONDATTR explain the anomaly probability: set the detector's threshold "
                         "(explainer.theta)")
    from .condattr import anomaly_probability

    def value(ctx):
        score = explainer.context_score(ctx)
        return score if explainer.shapley_output == "score" else anomaly_probability(score, explainer.theta)
    return value


def context_shapley(explainer, inp: np.ndarray, observed: np.ndarray,
                    support_of: Callable[[np.ndarray], np.ndarray], desired: int) -> np.ndarray:
    """Shapley values (n, d) of the features over each instance's context
    (``explainer.context``), clipped at 0; ``support_of`` maps a context to K contexts
    (K, C, d) that replace the absent groups."""
    d = inp.shape[-1]
    wanted = cached_m(d, desired)
    groups = [[j] for j in range(d)]
    value = value_function(explainer)
    out = np.empty((len(inp), d), dtype=np.float32)
    for i in range(len(inp)):
        ctx = explainer.context(inp[i], observed[i])
        phi = group_shapley(value, ctx, support_of(ctx), groups, wanted, explainer.rng)
        out[i] = np.maximum(phi, 0.0)
    return out


def explain(explainer, inp: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """SHATS: (n, d), background = ``explainer.shats_background`` (``setup``)."""
    if explainer.shats_background is None:
        raise ValueError("SHATS needs background contexts (attribution.shats.setup)")
    bg = np.asarray(explainer.shats_background, dtype=np.float32)
    return context_shapley(explainer, inp, observed, lambda c: bg, explainer.shats_subsets or 20 * inp.shape[-1])


def setup(explainer, x_train: np.ndarray, background: int = 100, subsets: Optional[int] = None) -> None:
    """ShaTS's background: ``background`` benign contexts evenly spaced over the validation
    part of the training file (benign data only: the repository's detectors are trained
    without attacks; the paper's background is a stratified sample of its labelled
    training data)."""
    from .protocol import validation_rows
    val = validation_rows(len(x_train), explainer.first_row)
    rows = val[np.unique(np.linspace(0, len(val) - 1, num=min(background, len(val))).astype(np.int64))]
    explainer.shats_background = explainer.contexts(x_train, rows)
    explainer.shats_subsets = subsets
