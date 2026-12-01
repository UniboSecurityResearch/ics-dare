"""Tuning and final parts of a test file: the one definition used by the whole repository.

main_train.py chooses threshold and window on the TUNING part of the test file and
reports its metrics on the FINAL part (``utils.custom_train_test_split`` with
``test_size=0.7`` and no shuffling, i.e. scikit-learn's ``train_test_split``):

* every dataset but BATADAL (SWaT, WADI, HAI, TEP, BATADAL-2, ...): tuning = the first
  ``n - ceil(0.7 n)`` rows, final = the rest;
* BATADAL: the reverse (its first rows contain no attack), tuning = the last
  ``ceil((1 - 0.7) n)`` rows, final = the rows before them.

``evaluation_part`` says on which part a detector is evaluated: the final part, or the
whole file for the TEP files (their only attack is in the tuning part) and BATADAL-2.

On SWaT (449 919 test rows) the final part starts at row 134 975. Every script that needs
the border gets it from here instead of writing the number.
"""
from __future__ import annotations

import csv
import math
from typing import NamedTuple

TEST_SIZE = 0.7  # share of the test file in the final part (main_train.py default)

TEST_FILES = {
    "SWAT": "data/SWAT/SWATv0_test.csv",
    "SWAT-CLEAN": "data/SWAT/SWATv0_test.csv",
    "WADI": "data/WADI/WADI_test.csv",
    "WADI-CLEAN": "data/WADI/WADI_test.csv",
    "BATADAL": "data/BATADAL/test_dataset_1.csv",
    "BATADAL-2": "data/BATADAL/test_dataset_2.csv",
    "BATADAL-2-WB": "data/BATADAL/test_whitebox_attack.csv",
    "HAI": "data/HAI/HAI_test.csv",
    "TEP": "data/TEP/TEP_test.csv",
}


def test_file(dataset: str) -> str:
    """Path of the test file of ``dataset`` (``TEP:<manipulation>``: one of the TEP
    manipulations, data/TEP/manipulations/TEP_test_<manipulation>.csv)."""
    if dataset.startswith("TEP:"):
        return f"data/TEP/manipulations/TEP_test_{dataset[4:]}.csv"
    try:
        return TEST_FILES[dataset]
    except KeyError:
        raise ValueError(f"unknown dataset {dataset!r}") from None


class Bounds(NamedTuple):
    """Half-open row ranges [start, end) of the two parts of a test file."""

    tune_start: int
    tune_end: int
    final_start: int
    final_end: int

    def part(self, name: str) -> tuple:
        """(start, end) of 'tune', 'final' or 'all'."""
        if name == "tune":
            return self.tune_start, self.tune_end
        if name == "final":
            return self.final_start, self.final_end
        if name == "all":
            return 0, max(self.tune_end, self.final_end)
        raise ValueError(f"unknown part {name!r} (tune, final, all)")


def bounds(dataset: str, n_rows: int, test_size: float = TEST_SIZE) -> Bounds:
    """Row ranges of the tuning and final parts, exactly as
    ``utils.custom_train_test_split(dataset, X, Y, test_size, shuffle=False)`` cuts them
    (same float arithmetic as scikit-learn: ``n_test = ceil(test_size * n)``)."""
    n = int(n_rows)
    if n <= 0:
        raise ValueError("n_rows must be positive")
    if dataset == "BATADAL":
        # custom_train_test_split calls train_test_split(..., test_size=1 - test_size)
        # and keeps the HEAD as the final part, the tail as the tuning part.
        n_tune = int(math.ceil((1 - test_size) * n))
        return Bounds(n - n_tune, n, 0, n - n_tune)
    n_final = int(math.ceil(test_size * n))
    return Bounds(0, n - n_final, n - n_final, n)


# Test files whose attacks are not spread over the file: the TEP files have their only
# attack in the tuning part (rows 10000-14000 of 96001); BATADAL-2 / BATADAL-2-WB are extra
# test files for detectors tuned on BATADAL. They are evaluated on the whole file.
WHOLE_FILE_DATASETS = ("TEP", "BATADAL-2", "BATADAL-2-WB")


def evaluation_part(dataset: str) -> str:
    """The part of the test file on which a detector is evaluated: "final" (the part not
    used to choose threshold and window), or "all" for WHOLE_FILE_DATASETS and the TEP
    manipulations."""
    return "all" if dataset in WHOLE_FILE_DATASETS or dataset.startswith("TEP:") else "final"


def final_start(dataset: str, n_rows: int, test_size: float = TEST_SIZE) -> int:
    """First row of the final part. Only for datasets whose final part is the tail."""
    b = bounds(dataset, n_rows, test_size)
    if b.final_end != n_rows:
        raise ValueError(f"the final part of {dataset} is not the tail of the test file; "
                         "use splits.bounds()")
    return b.final_start


# Rows of the processed test files (process_SWaT.py, ...), used by test_rows() only when the
# file is not on this machine (e.g. to analyse copied results on a laptop).
KNOWN_TEST_ROWS = {"SWAT": 449919, "SWAT-CLEAN": 449919, "HAI": 402005, "TEP": 96001}


def test_rows(dataset: str) -> int:
    """Number of data rows of the processed test file (header excluded), without
    loading it into memory. Run from the repository root. Without the file, the known
    length of KNOWN_TEST_ROWS."""
    path = test_file(dataset)
    try:
        with open(path, newline="") as fd:
            return sum(1 for _ in csv.reader(fd)) - 1
    except FileNotFoundError:
        known = KNOWN_TEST_ROWS.get("TEP" if dataset.startswith("TEP:") else dataset)
        if known is not None:
            return known
        raise
