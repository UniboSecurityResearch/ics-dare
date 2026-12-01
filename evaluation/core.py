# Ported from ipal_evaluate v1.3.2 (https://github.com/ipal-ids/ipal_evaluate, commit
# fd247ac, MIT licence: evaluation/LICENSE-ipal_evaluate): evaluate/utils.py and the
# non-I/O part of evaluate/evaluate.py. Changes: the dataset checks are functions that
# return an error message instead of calling exit().
"""The evaluation loop of ipal-evaluate: every metric, in order, on one dataset."""
from __future__ import annotations

import traceback
from enum import IntEnum, unique
from typing import Any, Dict, List, Optional

import numpy as np

from . import settings
from .metrics.utils import get_all_metrics

REQUIRED_KEYS = ["id", "timestamp", "malicious", "ids"]


@unique
class ADLabels(IntEnum):
    # Default 2-class scenario
    ANOMALY = 1
    NON_ANOMALOUS = 0

    @staticmethod
    def from_is_malicious(malicious: bool):
        return ADLabels.ANOMALY if malicious else ADLabels.NON_ANOMALOUS

    @staticmethod
    def default_order():
        return [ADLabels.ANOMALY.value, ADLabels.NON_ANOMALOUS.value]

    @staticmethod
    def reverse_order():
        return [ADLabels.NON_ANOMALOUS.value, ADLabels.ANOMALY.value]


def parse_ipal_input(dataset):
    """Extracts truth labels (from the dataset), and the IDS' classification result

    Args:
        dataset: a list of IPAL messages

    Returns:
        (truth, ids-classification)
    """

    truth = np.empty(len(dataset), dtype=int)
    predicted = np.empty(len(dataset), dtype=int)

    for i, ipal in enumerate(dataset):
        truth[i] = ADLabels.from_is_malicious(ipal["malicious"]).value
        predicted[i] = ADLabels.from_is_malicious(ipal["ids"]).value

    return truth, predicted


def check_timed_attacks_keys(attacks: List[Dict[str, Any]]) -> bool:
    error = False
    for attack in attacks:
        for key in ["id", "start", "end"]:
            if key not in attack.keys():
                settings.logger.error(
                    f"Invalid attack format {str(attack)}: missing key '{key}'"
                )
                error = True
    return error


def check_timed_attacks_order(attacks: List[Dict[str, Any]]) -> bool:
    error_detected = False
    warnings = []

    sorted_attacks = sorted(attacks, key=lambda x: x["start"])

    # Check if attacks are in the correct chronological order
    for i, attack in enumerate(attacks):
        if attack != sorted_attacks[i]:
            original_index = attacks.index(sorted_attacks[i])
            warnings.append(
                f"Attack {i} with id '{attack['id']}' is out of order: "
                f"starts {'after' if sorted_attacks[i]['start'] < attack['start'] else 'before'} "
                f"attack {original_index} with id '{sorted_attacks[i]['id']}'."
            )
            error_detected = True

    if error_detected:
        settings.logger.error(
            f"Attacks must be sorted chronologically. {' '.join(warnings)} "
            "Fix the attack file to ensure that metrics are computed correctly."
        )

    # Check for overlapping attacks
    overlap_warnings = []
    for i in range(1, len(sorted_attacks)):
        if sorted_attacks[i]["start"] <= sorted_attacks[i - 1]["end"]:
            overlap_warnings.append(
                f"Attack with id '{sorted_attacks[i]['id']}' starts at timestamp {sorted_attacks[i]['start']} "
                f"before attack with id '{sorted_attacks[i - 1]['id']}' "
                f"ends at timestamp {sorted_attacks[i - 1]['end']}."
            )

    if overlap_warnings:
        settings.logger.warning(
            f"Attacks must be non-overlapping. {' '.join(overlap_warnings)} "
            "Some metrics might not be computed correctly."
        )

    return error_detected


def check_dataset(dataset: List[Dict[str, Any]]) -> Optional[str]:
    """The checks ipal-evaluate makes before evaluating; an error message or None."""
    if settings.timed_dataset and not all("timestamp" in d for d in dataset):
        return "'timestamp' is not in dataset, but timed-dataset was set"

    if settings.timed_dataset and not all(
        dataset[i]["timestamp"] <= dataset[i + 1]["timestamp"]
        for i in range(len(dataset) - 1)
    ):
        return "Dataset is not strictly ordered by timestamp"
    return None


def evaluate(
    attacks: List[Dict[str, Any]], truth, predicted, dataset
) -> Dict[str, Any]:
    ergs = {}
    metrics = get_all_metrics()

    for name, metric in metrics.items():
        if metric.check_requirements(ergs, attacks, settings.timed_dataset):
            try:
                # Update ergs with the new calculated values
                ergs.update(metric.calculate(truth, predicted, dataset, attacks, ergs))
                settings.logger.info(f"Calculated '{name}' metric.")
            except Exception as e:
                settings.logger.error(f"Failed calculating the '{name}' metric!")
                settings.logger.debug(traceback.format_exc())
                settings.logger.error(str(e))

                # Ensure that all metric results are set to None if an error occurs
                for real_name in metric.defines():
                    ergs[real_name] = None
        else:
            # If requirements aren't met, set all expected metric results to None
            ergs.update({real_name: None for real_name in metric.defines()})

    return ergs
