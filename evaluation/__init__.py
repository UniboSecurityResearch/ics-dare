"""IPAL-style evaluation of anomaly detectors.

The metrics of ipal_evaluate (Wolsing et al., RAID 2022; https://github.com/ipal-ids/ipal_evaluate),
ported into this repository: point-based (confusion matrix, precision, recall, F-scores,
MCC, ...), scenario-based (detected scenarios, per-scenario recall, detection delay, time
to detection, true and false positive alarms) and time-aware (eTaPR, BATADAL, NAB,
affiliation). See evaluation/README.md.

    from evaluation import evaluate_arrays
    metrics = evaluate_arrays(attack_mask, flagged)          # one value per row
    metrics, _, _ = evaluate_part(flagged, ids, "SWAT-CLEAN") # the final part of a test file
    python3 -m evaluation file.ipal.gz --attacks attacks.json # the ipal-evaluate command
"""
from .adapters import (SUMMARY, attack_ids, attacks_from_ids, evaluate_arrays, evaluate_part,
                       evaluate_records, summary, to_records, write_attacks, write_ipal, write_metrics)
from .metrics.utils import get_all_metrics

__all__ = ["SUMMARY", "attack_ids", "attacks_from_ids", "evaluate_arrays", "evaluate_part",
           "evaluate_records", "summary", "to_records",
           "write_attacks", "write_ipal", "write_metrics", "get_all_metrics"]
