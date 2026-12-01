"""Attribution of the detectors' alarms to the manipulated features.

The methods and the evaluation of Fung, Zeng and Bauer, "Attributions for ML-based ICS
anomaly detection: from theory to practice" (NDSS 2024, ics-anomaly-attribution,
Apache-2.0), ported to TensorFlow 2 and to every detector of this repository; the
ground truth (which features each attack manipulates) is attack_table.py. See
attribution/README.md and main_attribution.py.

    from attribution import DetectorExplainer, explain_rows, aggregate, timing_ranks
"""
from .explain import (GRADIENT_METHODS, METHODS, DetectorExplainer, aggregate, background_subset, benign_windows,
                      explain_rows, fung_gflasso, l1_linear_fit)
from .ranking import ensemble, first_detection, normalise, rank_of, sample_rows, timing_ranks

__all__ = ["GRADIENT_METHODS", "METHODS", "DetectorExplainer", "aggregate", "background_subset", "benign_windows",
           "explain_rows", "fung_gflasso", "l1_linear_fit", "ensemble", "first_detection", "normalise", "rank_of", "sample_rows",
           "timing_ranks"]
