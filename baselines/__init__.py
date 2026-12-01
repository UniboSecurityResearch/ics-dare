"""IPAL baselines: six detectors of the IPAL IDS framework (Wolsing et al., RAID 2022;
github.com/ipal-ids/ipal_ids_framework, MIT licence) ported to this repository's
standardised series. baselines/README.md describes them; main_train_baseline.py trains
them.

    BASELINES[kind]           the class of a model type of detector/store.BASELINE_MODELS
    load_baseline(prefix)     the baseline saved at prefix (+ ".json", ".pkl")
"""
from __future__ import annotations

from .autoregression import Autoregression
from .base import ALERT_FLOOR, UNKNOWN_SCORE, Baseline
from .geco import GeCo
from .histogram import Histogram
from .isolationforest import IsolationForest
from .minmax import MinMax
from .steadytime import SteadyTime

BASELINES = {
    "MINMAX": MinMax,
    "HISTOGRAM": Histogram,
    "STEADYTIME": SteadyTime,
    "AUTOREGRESSION": Autoregression,
    "GECO": GeCo,
    "ISOLATIONFOREST": IsolationForest,
}


def load_baseline(path_prefix: str) -> Baseline:
    """The baseline written by main_train_baseline.py (or Baseline.save) at ``path_prefix``:
    reads ``path_prefix + ".json"`` (its "baseline" key) and, for Isolation Forest,
    ``path_prefix + ".pkl"``."""
    return Baseline.load(path_prefix)


__all__ = ["BASELINES", "Baseline", "load_baseline", "ALERT_FLOOR", "UNKNOWN_SCORE", "MinMax", "Histogram",
           "SteadyTime", "Autoregression", "GeCo", "IsolationForest"]
