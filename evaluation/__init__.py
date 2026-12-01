"""IPAL-style evaluation of anomaly detectors.

The metrics of ipal_evaluate (Wolsing et al., RAID 2022; https://github.com/fkie-cad/ipal_evaluate),
ported into this repository: point-based (confusion matrix, precision, recall, F-scores,
MCC, ...), scenario-based (detected scenarios, per-scenario recall, detection delay, time
to detection, true and false positive alarms) and time-aware (eTaPR, BATADAL, NAB,
affiliation). See evaluation/README.md.

    from evaluation import evaluate_arrays
    metrics = evaluate_arrays(attack_mask, flagged)          # one value per row
    python3 -m evaluation file.ipal.gz --attacks attacks.json # the ipal-evaluate command
"""
from .adapters import (attack_ids, attacks_from_ids, evaluate_arrays, evaluate_records,
                       to_records, write_attacks, write_ipal, write_metrics)
from .metrics.utils import get_all_metrics

__all__ = ["attack_ids", "attacks_from_ids", "evaluate_arrays", "evaluate_records", "to_records",
           "write_attacks", "write_ipal", "write_metrics", "get_all_metrics"]
