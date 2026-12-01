"""From the arrays of this repository to the IPAL format, and back to metrics.

The detectors here give one decision per row of a test file; the dataset gives one label
per row. IPAL (and therefore every metric in evaluation/metrics) works on a list of
messages ``{"id", "timestamp", "malicious", "ids"}`` and on an attack file
``[{"id", "start", "end"}, ...]`` with INCLUSIVE ends. This module builds both, so that
the same numbers come out of ``evaluate_arrays`` and of ``python3 -m evaluation`` (or the
original ``ipal-evaluate``) run on the files written by ``write_ipal`` / ``write_attacks``.

Conventions:
  * ``timestamp`` is the row index in the test file (1 row per second on SWaT and WADI,
    so time-based metrics are in seconds; 1 row every 15 minutes in this repository's
    BATADAL files, so divide by 4 for hours);
  * ``attack_ids`` numbers the labelled runs of the WHOLE test file 1, 2, ..., so an
    attack keeps its number in the tuning and in the final part; the rest of the
    repository passes the documented numbers of attack_table.row_ids instead;
  * ``malicious`` is the attack id (an int >= 1) on attack rows and ``False`` elsewhere,
    as IPAL does: Scenario-Recall uses it to find the attack of each row.
Only these four keys are written: no reading of the plant leaves the cluster.
"""
from __future__ import annotations

import gzip
import json
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import settings
from .core import check_dataset, check_timed_attacks_keys, check_timed_attacks_order, evaluate, parse_ipal_input


def attack_ids(attack_mask: np.ndarray) -> np.ndarray:
    """Number the runs of True in ``attack_mask``: 1, 2, ... (0 on benign rows)."""
    mask = np.asarray(attack_mask, dtype=bool)
    starts = mask & ~np.r_[False, mask[:-1]]
    ids = np.cumsum(starts)
    return np.where(mask, ids, 0).astype(np.int64)


def attacks_from_ids(ids: np.ndarray, timestamps: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    """IPAL attack list (inclusive start and end timestamps) of the attacks in ``ids``.
    An attack cut by the border of a part keeps its id and gets the clipped interval."""
    ids = np.asarray(ids)
    ts = np.arange(len(ids)) if timestamps is None else np.asarray(timestamps)
    attacks = []
    for a in np.unique(ids[ids > 0]):
        rows = np.flatnonzero(ids == a)
        attacks.append({"id": int(a), "start": _num(ts[rows[0]]), "end": _num(ts[rows[-1]])})
    attacks.sort(key=lambda x: x["start"])
    return attacks


def to_records(ids: np.ndarray, predicted: np.ndarray, timestamps: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    """IPAL messages, one per row."""
    ids = np.asarray(ids)
    pred = np.asarray(predicted).astype(bool)
    if len(ids) != len(pred):
        raise ValueError(f"{len(ids)} labels but {len(pred)} decisions")
    ts = np.arange(len(ids)) if timestamps is None else np.asarray(timestamps)
    return [{"id": i, "timestamp": _num(t), "malicious": (int(a) if a > 0 else False), "ids": bool(p)}
            for i, (t, a, p) in enumerate(zip(ts, ids, pred))]


def evaluate_records(records: List[Dict[str, Any]], attacks: Optional[List[Dict[str, Any]]],
                     timed: bool = True) -> Dict[str, Any]:
    """Every metric of ipal-evaluate on IPAL messages; same keys as its JSON output."""
    settings.timed_dataset = timed
    if timed and attacks is not None:
        if check_timed_attacks_keys(attacks) or check_timed_attacks_order(attacks):
            raise ValueError("invalid attack list (see the log)")
    error = check_dataset(records)
    if error:
        raise ValueError(error)
    truth, predicted = parse_ipal_input(records)
    ergs = evaluate(attacks, truth, predicted, records)
    ergs["_evaluation-config"] = settings.evaluation_settings_to_dict()
    return ergs


def evaluate_arrays(attack_mask_or_ids: np.ndarray, predicted: np.ndarray,
                    timestamps: Optional[np.ndarray] = None,
                    attacks: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Every metric of ipal-evaluate on one decision per row.

    ``attack_mask_or_ids`` is either a boolean attack mask (attacks are numbered here)
    or attack ids as returned by ``attack_ids`` on the whole test file (keep them when
    evaluating a part, so that ids are stable)."""
    labels = np.asarray(attack_mask_or_ids)
    ids = attack_ids(labels) if labels.dtype == bool else labels.astype(np.int64)
    records = to_records(ids, predicted, timestamps)
    if attacks is None:
        attacks = attacks_from_ids(ids, timestamps)
    return evaluate_records(records, attacks)


# The scalar metrics most used in ICS papers: the columns of every summary table of the
# repository (tools/evaluate_detectors.py, adversarial, concealment, purification).
SUMMARY = ["F1", "Precision", "Recall", "Fallout", "MCC",
           "Detected-Scenarios-Percent", "Average-Time-to-Detection", "Detection-Delay",
           "TPA", "FPA", "Penalty-Score",
           "eTaP", "eTaR", "eTaF1",
           "Affiliation-Precision", "Affiliation-Recall", "Affiliation-F1",
           "NAB-score-default", "BATADAL"]


def evaluate_part(flagged: np.ndarray, ids: np.ndarray, dataset: str, part: str = "final",
                  first: int = 0, last: Optional[int] = None):
    """Every metric of ipal-evaluate on one part of a test file (``splits.py``).

    ``flagged`` is the detector's decision on every row of the test file, ``ids`` the
    attack id of every row (``attack_table.row_ids``: documented numbers, stable across
    parts). Rows before ``first`` and from ``last`` on are not scored by the detector
    (sequence models need a history) and are left out. Returns the metrics, the IPAL
    messages and the attack list, so that callers can also write the files."""
    import splits  # repository root; imported here so that ``python3 -m evaluation`` needs nothing else

    ids = np.asarray(ids)
    flagged = np.asarray(flagged)
    if len(ids) != len(flagged):
        raise ValueError(f"{len(ids)} labels but {len(flagged)} decisions")
    start, end = splits.bounds(dataset, len(ids)).part(part)
    start, end = max(start, int(first)), min(end, len(ids) if last is None else int(last))
    if end <= start:
        raise ValueError(f"no scored row in the {part} part")
    rows = np.arange(start, end)
    records = to_records(ids[start:end], flagged[start:end], rows)
    attacks = attacks_from_ids(ids[start:end], rows)
    return evaluate_records(records, attacks), records, attacks


def summary(metrics: Dict[str, Any], keys: Sequence[str] = SUMMARY, prefix: str = "") -> Dict[str, Any]:
    """The SUMMARY metrics of an ``evaluate_*`` result, as a flat dict (``prefix`` + key)."""
    return {prefix + k: metrics.get(k) for k in keys}


def write_ipal(path: str, records: Sequence[Dict[str, Any]]) -> None:
    """One JSON message per line; gzip if the name ends in .gz (ipal-evaluate reads both)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt") as fd:
        for r in records:
            fd.write(json.dumps(r) + "\n")


def write_attacks(path: str, attacks: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w") as fd:
        json.dump(list(attacks), fd, indent=4)


def write_metrics(path: str, ergs: Dict[str, Any]) -> None:
    with open(path, "w") as fd:
        json.dump(ergs, fd, indent=4, default=_json_default)


def _num(x):
    x = x.item() if isinstance(x, np.generic) else x
    return int(x) if float(x).is_integer() else float(x)


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"not JSON serialisable: {type(x)}")
