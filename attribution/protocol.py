"""The evaluation protocol of main_attribution.py (attribution/EVALUATION.md): when an
attack is explained, when the detector detects it, and two checks of an attribution
against the detector it explains.

Timings (Fung et al., NDSS 2024, Sec. IV-B), as the first scored row explained:

  early       the attack start: the input window ends where the attack begins (for a
              forecaster only the observed row is manipulated)          [was "ideal"]
  best-guess  the input window starts at the attack start: start + L for a forecaster
              with an L-row window, the start itself for an autoencoder
  practical   the first detection of the attack: the input window immediately precedes
              the detection (the timing of prior work)                  [was "real"]

"<timing>+N" explains from N rows later (Fung et al.'s best ensemble explains 25 to 50 s
after the detection: practical+25 with 25 samples).

Checks (attribution/EVALUATION.md):

  deletion       replace the k top-ranked features of the context of a scored row (its
                 input window and observed row, from the attack start on) with a
                 reference value and recompute the anomaly score; a faithful attribution
                 lowers it fastest (LEMNA's feature-deduction test, Guo et al. CCS 2018;
                 descriptive accuracy, Warnecke et al. EuroS&P 2020)
  randomization  the same attributions for the detector with re-initialised weights; an
                 attribution that does not change does not depend on what the detector
                 learned (model-randomisation test, Adebayo et al. NeurIPS 2018)
"""
from __future__ import annotations

import argparse
import re
from typing import Optional, Sequence, Tuple

import numpy as np

TIMINGS = ("early", "best-guess", "practical")
ALIASES = {"ideal": "early", "real": "practical"}
_TIMING = re.compile(r"^(early|best-guess|practical|ideal|real)(?:\+(\d+))?$")


def timing_arg(text: str) -> str:
    """argparse type: a timing name, the old names mapped (ideal: early, real: practical)."""
    m = _TIMING.match(str(text).strip().lower())
    if not m:
        raise argparse.ArgumentTypeError(f"{text!r}: one of {', '.join(TIMINGS)}, optionally +N (practical+25)")
    base = ALIASES.get(m.group(1), m.group(1))
    return base + (f"+{int(m.group(2))}" if m.group(2) and int(m.group(2)) else "")


def parse_timing(name: str) -> Tuple[str, int]:
    base, _, offset = timing_arg(name).partition("+")
    return base, int(offset or 0)


def timing_row(timing: str, start: int, window_offset: int, detection: Optional[int]) -> Optional[int]:
    """First scored row explained for an attack starting at ``start``. ``window_offset``:
    rows from the start of the input window to the scored row (DetectorExplainer.first_row:
    L for a forecaster, 0 for an autoencoder, the history for an IPAL baseline); None for
    "practical" when the attack is missed."""
    base, offset = parse_timing(timing)
    if base == "early":
        return int(start) + offset
    if base == "best-guess":
        return int(start) + int(window_offset) + offset
    return None if detection is None else int(detection) + offset


# ---------------------------------------------------------------------- detection
def instance_scores(model, model_type: str, history: Optional[int], score_kind: str, x: np.ndarray,
                    batch: int, rows: Optional[np.ndarray] = None) -> np.ndarray:
    """The anomaly score of every row of ``x`` (NaN where the detector cannot score), or
    of the given ``rows`` only (an array of their scores)."""
    from adversarial.constants import CLASSIFIER_MODELS, WINDOW_MODELS
    if model_type in WINDOW_MODELS or model_type in CLASSIFIER_MODELS:  # not in the adversarial package
        from .explain import DetectorExplainer
        ex = DetectorExplainer(model, model_type, history, batch=batch)
        idx = np.arange(ex.first_row, len(x), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
        if idx.size and (idx.min() < ex.first_row or idx.max() >= len(x)):
            raise ValueError(f"rows outside [{ex.first_row}, {len(x)})")
        step = max(1, int(batch)) * 4
        scores = np.concatenate([ex.score(ex.inputs(x, idx[i:i + step]), np.asarray(x[idx[i:i + step]]))
                                 for i in range(0, len(idx), step)]) if idx.size else np.empty(0)
        if rows is not None:
            return scores
        out = np.full(len(x), np.nan)
        out[idx] = scores
        return out
    from adversarial.context import ModelAdapter
    from adversarial.errors import instance_detection_scores, model_errors_numpy
    from adversarial.targets import valid_target_bounds
    adapter = ModelAdapter(predictor=model, keras_model=model, source_description="attribution")
    first, last = valid_target_bounds(model_type, len(x), history, 0)
    idx = np.arange(first, last, dtype=np.int64)
    if rows is not None:
        idx = np.asarray(rows, dtype=np.int64)
        if idx.size and (idx.min() < first or idx.max() >= last):
            raise ValueError(f"rows outside [{first}, {last})")
    errors = model_errors_numpy(adapter, x, model_type, idx, history if history is not None else 0, 0, batch)
    scores = instance_detection_scores(errors, score_kind)
    if rows is not None:
        return scores
    out = np.full(len(x), np.nan)
    out[idx] = scores
    return out


def detection_flags(scores: np.ndarray, theta: float, window: int, model_type: str) -> np.ndarray:
    """The detector's decision on every row (the rule of the repository's detectors, on
    the scored rows only)."""
    from adversarial.detector import repo_cached_detect
    valid = np.flatnonzero(~np.isnan(scores))
    flagged = np.zeros(len(scores), dtype=bool)
    if valid.size:
        flagged[valid] = repo_cached_detect(scores[valid], float(theta), int(window), model_type, "same")
    return flagged


def validation_rows(n_train: int, first_row: int, validation: float = 0.2) -> np.ndarray:
    """The rows of the chronological validation part of the training file (main_train.py)."""
    return np.arange(max(int(n_train * (1 - validation)), int(first_row)), n_train, dtype=np.int64)


# ---------------------------------------------------------------------- deletion
def deletion_curve(explainer, x: np.ndarray, row: int, order: Sequence[int], k_max: int, start: int,
                   reference: np.ndarray) -> np.ndarray:
    """Anomaly score of the scored ``row`` after deleting its first k features of
    ``order``, k = 0..k_max (k_max + 1,). Deleting a feature replaces its values with
    ``reference`` in the input window and the observed row, on the rows from the attack
    ``start`` on (what precedes the attack is benign and stays): a value per feature (d,),
    or a series aligned with ``x`` (T, d), the attack-free twin, whose values at the same
    rows undo exactly what the attack did to the feature."""
    order = np.asarray(order, dtype=np.int64)[:k_max]
    k_max = len(order)
    inp = np.repeat(explainer.inputs(x, [row]), k_max + 1, axis=0)
    obs = np.repeat(np.asarray(x[[row]], dtype=np.float32), k_max + 1, axis=0)
    window = explainer.window_rows(row)
    attacked = window >= start
    ref = np.asarray(reference, dtype=np.float32)
    if ref.ndim == 2:  # a series aligned with x (the attack-free twin): its values at those rows
        ref_win, ref_obs = ref[window], ref[row]
    else:
        ref_win, ref_obs = np.broadcast_to(ref, (len(window), ref.shape[-1])), ref
    for k in range(1, k_max + 1):
        feats = order[:k]
        inp[k][np.ix_(attacked, feats)] = ref_win[np.ix_(attacked, feats)]
        if row >= start:
            obs[k, feats] = ref_obs[feats]
    return explainer.score(inp, obs)


def deletion_summary(explainer, x: np.ndarray, rows: Sequence[int], scores: np.ndarray, truth: Sequence[int],
                     k_max: int, start: int, reference: np.ndarray) -> dict:
    """Mean over ``rows`` of the deletion curve s_k / s_0 of the ranking ``scores`` (N, d):
    deletion_auc = mean over k = 1..k_max (lower: more faithful), deletion_at_m at k = m,
    the number of manipulated features ``truth``, and oracle_at_m deleting exactly them."""
    m = len(truth)
    auc, at_m, oracle = [], [], []
    for r, s in zip(rows, scores):
        order = np.argsort(-np.asarray(s, dtype=np.float64), kind="stable")
        curve = deletion_curve(explainer, x, int(r), order, max(k_max, m), start, reference)
        base = float(curve[0])
        if not np.isfinite(base) or base <= 0:
            continue
        c = curve / base
        auc.append(float(np.mean(c[1:k_max + 1])))
        at_m.append(float(c[m]))
        rest = [j for j in order if j not in set(truth)]
        oracle.append(float(deletion_curve(explainer, x, int(r), list(truth) + rest, m, start, reference)[m] / base))
    if not auc:
        return dict(rows=0, deletion_auc=float("nan"), deletion_at_m=float("nan"), oracle_at_m=float("nan"))
    return dict(rows=len(auc), deletion_auc=float(np.mean(auc)), deletion_at_m=float(np.mean(at_m)),
                oracle_at_m=float(np.mean(oracle)))


# ---------------------------------------------------------------------- randomization
def randomized_model(model, seed: int = 0):
    """A copy of a Keras model with every weight re-initialised (its initialisers)."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(int(seed))
    clone = tf.keras.models.clone_model(model)
    if not clone.built:
        clone.build(model.input_shape)
    return clone


def spearman_rows(a: np.ndarray, b: np.ndarray) -> float:
    """Mean Spearman rank correlation of the rows of two (N, d) score arrays (rows where
    either is constant are left out)."""
    from scipy.stats import spearmanr
    vals = []
    for u, v in zip(np.atleast_2d(a), np.atleast_2d(b)):
        if np.ptp(u) == 0 or np.ptp(v) == 0:
            continue
        vals.append(float(spearmanr(u, v)[0]))
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------------- cause and symptoms
def twin_check(x: np.ndarray, twin: np.ndarray, start: int, atol: float = 1e-5) -> bool:
    """Whether ``twin`` is the attack-free twin of ``x``: the same length and equal before
    the first attack ``start`` (TEP: the training file is the simulation the
    manipulations restart from)."""
    return len(twin) == len(x) and start > 0 and np.allclose(x[:start], twin[:start], atol=atol)


def context_effect(explainer, x: np.ndarray, twin: np.ndarray, row: int, start: int, std: np.ndarray) -> np.ndarray:
    """What the attack did to each feature in the context of the scored ``row`` (its input
    window and observed row, from the attack ``start`` on): max |x - twin| / std (d,)."""
    rows = np.append(explainer.window_rows(row), int(row))
    rows = rows[rows >= start]
    if not len(rows):
        return np.zeros(x.shape[1])
    s = np.where(std > 0, std, 1.0)
    return np.max(np.abs(np.asarray(x[rows], np.float64) - np.asarray(twin[rows], np.float64)) / s, axis=0)


def cause_symptoms(scores: np.ndarray, k: int, truth: Sequence[int], effect: np.ndarray,
                   threshold: float = 1.0) -> dict:
    """Where a ranking puts the root cause ``k`` (a manipulated feature) relative to the
    symptoms, the other features the attack moved by more than ``threshold`` standard
    deviations (``effect``, context_effect). Keys: n_symptoms; symptom_best_rank (rank of
    the highest-ranked symptom); root_first_affected (k is ranked above every symptom);
    top5_root / top5_symptom / top5_unaffected (shares of the top 5); effect_spearman
    (rank correlation of the ranking with the effect: following the attack's footprint)."""
    from scipy.stats import spearmanr
    from .ranking import rank_of
    s = np.asarray(scores, dtype=np.float64)
    d = len(s)
    root = set(int(t) for t in truth)
    symptoms = [j for j in range(d) if j not in root and effect[j] > threshold]
    ranks = np.array([rank_of(s, j) for j in range(d)])
    top5 = np.argsort(-s, kind="stable")[:5]
    out = dict(n_symptoms=len(symptoms),
               symptom_best_rank=int(ranks[symptoms].min()) if symptoms else "",
               root_first_affected=bool(not symptoms or ranks[k] < ranks[symptoms].min()),
               top5_root=float(np.mean([j in root for j in top5])),
               top5_symptom=float(np.mean([j in symptoms for j in top5])),
               top5_unaffected=float(np.mean([j not in root and j not in symptoms for j in top5])))
    out["effect_spearman"] = (float(spearmanr(s, effect)[0]) if np.ptp(s) > 0 and np.ptp(effect) > 0
                              else float("nan"))
    return out


def twin_decomposition(explainer, x: np.ndarray, twin: np.ndarray, row: int, start: int, truth: Sequence[int],
                       effect: np.ndarray, threshold: float = 1.0) -> dict:
    """The anomaly score of the scored ``row`` with the attack undone (the twin's values,
    deletion_curve) on the root causes (score_root), on the symptoms (score_symptoms), on
    both (score_affected) and on every feature (score_clean: the attack-free context),
    each as a share of the score with the attack (score_attack)."""
    d = x.shape[1]
    root = [int(t) for t in truth]
    symptoms = [j for j in range(d) if j not in root and effect[j] > threshold]
    groups = dict(root=root, symptoms=symptoms, affected=root + symptoms, clean=list(range(d)))
    base = float(deletion_curve(explainer, x, row, [], 0, start, twin)[0])
    out = dict(score_attack=base, n_symptoms=len(symptoms))
    for name, feats in groups.items():
        if not feats:
            out[f"score_{name}"] = 1.0
            continue
        s = float(deletion_curve(explainer, x, row, feats, len(feats), start, twin)[-1])
        out[f"score_{name}"] = s / base if base > 0 else float("nan")
    return out
