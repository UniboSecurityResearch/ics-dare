# Adapted from ics-anomaly-attribution (https://github.com/pwwl/ics-anomaly-attribution,
# commit 91e6947), Copyright 2023 Lujo Bauer, Clement Fung, Apache License 2.0:
# main_feature_properties.py and utils/tep_utils.py (scores_to_rank). Differences:
# attribution/README.md.
"""How well an attribution points at the manipulated feature.

For one attack and one manipulated feature f, an attribution method gives a score per
feature at each of N consecutive scored rows (from the attack start: "ideal" timing,
or from the detector's first alarm in the attack: "real" timing). The rank of f is 1
when f has the largest score. Per (attack, feature, method), as in Fung et al.:

  rank_first  the rank at the first row (the moment of detection, for "real")
  rank_mean   the mean rank over the N rows
  rank_best   the best rank over the N rows
  rank_tavg   the rank of the time average of the scores, each row's scores first
              normalised to sum 1

Fung et al.'s AvgRank divides a rank by the number of features (``normalised_rank``);
attribution/EVALUATION.md describes the whole evaluation protocol.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np


def rank_of(scores: np.ndarray, index: int) -> int:
    """Rank of feature ``index`` (1 = largest score). Ties count against it: a method
    that gives several features the same score does not get the best of their ranks
    (an all-zero attribution ranks every feature last)."""
    s = np.asarray(scores, dtype=np.float64)
    v = s[index]
    return int(np.sum(s > v) + np.sum(s == v))


def normalise(scores: np.ndarray) -> np.ndarray:
    """Each row divided by its sum (rows summing to 0 stay 0)."""
    s = np.asarray(scores, dtype=np.float64)
    total = s.sum(axis=-1, keepdims=True)
    return np.divide(s, total, out=np.zeros_like(s), where=total > 0)


def timing_ranks(scores: np.ndarray, index: int) -> Dict[str, float]:
    """rank_first, rank_mean, rank_best, rank_tavg of feature ``index`` from per-row
    scores (N, d)."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2 or len(s) == 0:
        raise ValueError("scores must be (N >= 1, d)")
    ranks = np.array([rank_of(row, index) for row in s])
    return dict(rank_first=int(ranks[0]), rank_mean=float(ranks.mean()), rank_best=int(ranks.min()),
                rank_tavg=rank_of(normalise(s).sum(axis=0), index))


def ensemble(per_method: Sequence[np.ndarray], weights: Optional[Sequence] = None) -> np.ndarray:
    """Sum of the row-normalised scores of several methods (Fung et al.'s "slice"
    average of MSE, SM and LEMNA). ``weights``: one per method, a number or a vector
    over the features (``beta_weights``)."""
    if weights is None:
        weights = [1.0] * len(per_method)
    return np.sum([np.asarray(w, dtype=np.float64) * normalise(s) for s, w in zip(per_method, weights)], axis=0)


def beta_weights(methods: Sequence[str], actuator_mask: np.ndarray, beta: float) -> list:
    """Fung et al.'s s_AVG-beta (NDSS 2024, Sec. IV-D): MSE + SM + LEMNA for a sensor,
    MSE + beta SM + beta LEMNA for an actuator. Every method but MSE gets weight beta on
    the actuator features; beta = 1 is the plain average (their best: beta = 2.5)."""
    mask = np.asarray(actuator_mask, dtype=bool)
    ml = np.where(mask, float(beta), 1.0)
    return [np.ones(mask.shape) if m == "MSE" else ml for m in methods]


def normalised_rank(rank: float, n_features: int) -> float:
    """Fung et al.'s AvgRank of one manipulation: rank / number of features (0.25: the
    manipulated feature is in the top 25 %)."""
    return float(rank) / float(n_features)


def recall_at_k(scores: np.ndarray, indices: Sequence[int], k: int) -> float:
    """Share of the manipulated features ``indices`` among the ``k`` top-scored ones
    (ties counted against them, as ``rank_of``): Recall@k of Mishra et al. (ECML PKDD
    2026) for attacks on several features."""
    s = np.asarray(scores, dtype=np.float64)
    return float(np.mean([rank_of(s, int(i)) <= k for i in indices]))


def group_scores(scores: np.ndarray, groups: Sequence[Optional[str]]):
    """Per-row score of every group of features (a process stage), the largest score of
    its features (the size of a stage does not count): (labels, (N, G))."""
    s = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    labels = sorted({g for g in groups if g is not None})
    out = np.stack([s[:, [i for i, g in enumerate(groups) if g == lab]].max(axis=1) for lab in labels], axis=1)
    return labels, out


def sample_rows(start: int, end: int, first_valid: int, count: int, from_row: Optional[int] = None) -> np.ndarray:
    """The scored rows explained for one attack [start, end): ``count`` consecutive rows
    from ``from_row`` (default: the attack start), never before the first row the
    detector can score nor after the attack (Fung et al. went on past the end of attacks
    shorter than the number of samples)."""
    s = max(start if from_row is None else int(from_row), int(first_valid))
    return np.arange(s, min(s + int(count), int(end)), dtype=np.int64)


def first_detection(flagged: np.ndarray, start: int, end: int) -> Optional[int]:
    """First flagged row of an attack [start, end), None if the attack is missed."""
    hits = np.flatnonzero(np.asarray(flagged[start:end], dtype=bool))
    return int(start + hits[0]) if hits.size else None
