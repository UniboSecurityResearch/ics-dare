"""The single decision rule (detector.detector.detection_rule) gives exactly what the seven
per-model cached_detect methods and adversarial.detector.repo_cached_detect gave before they
were unified (December 2026). The reference functions below are verbatim copies of those
implementations; do not edit them."""
import numpy as np
import pytest

from adversarial.detector import repo_cached_detect
from detector.autoencoder import AEED
from detector.cnn import ConvNN
from detector.detector import detection_rule
from detector.dnn import DeepNN
from detector.gru import GatedRecurrentUnit
from detector.identity import Identity
from detector.linear import Linear
from detector.lstm import LongShortTermMemory

CLASSES = [AEED, ConvNN, DeepNN, GatedRecurrentUnit, Identity, Linear, LongShortTermMemory]
WINDOWS = [1, 2, 3, 5, 10, 20, 30]


def reference_cached_detect(instance_errors, theta, window=1):
    # body of detector/{autoencoder,cnn,dnn,gru,identity,linear,lstm}.py cached_detect
    detection = instance_errors > theta
    if window > 1:
        detection = np.convolve(detection, np.ones(window), 'same') // window
    return detection


def reference_repo_cached_detect(instance_scores, theta, window, model_type="AE", gru_rule="same"):
    # body of adversarial/detector.py repo_cached_detect
    det = np.asarray(instance_scores, dtype=np.float64) > float(theta)
    if window <= 1:
        return det.astype(bool)
    if gru_rule not in ("same", "legacy"):
        raise ValueError(f"Unknown gru_rule: {gru_rule}")
    if model_type == "GRU" and gru_rule == "legacy":
        conv = np.convolve(det.astype(np.float64), np.ones(window), "full") // window
        filled = conv.copy()
        for idx in np.flatnonzero(conv):
            filled[idx - window: idx] = 1
        return filled[window - 1:].astype(bool)
    conv = np.convolve(det.astype(np.float64), np.ones(window), "same") // window
    return conv.astype(bool)


def cases(seed=0):
    rng = np.random.default_rng(seed)
    for n in (1, 7, 64, 500):
        for dtype in (np.float32, np.float64):
            # runs of high and low scores, so that windows matter
            base = rng.gamma(2.0, 0.05, size=n)
            bursts = rng.random(n) < 0.1
            spread = np.convolve(bursts, np.ones(15), "full")[7:7 + n]
            scores = (base + spread * 0.2).astype(dtype)
            thetas = [float(np.quantile(scores, q)) for q in (0.5, 0.9, 0.99)]
            thetas.append(float(scores[n // 2]))  # a score exactly equal to theta
            for theta in thetas:
                yield scores, theta


@pytest.mark.parametrize("window", WINDOWS)
def test_detection_rule_matches_per_model_methods(window):
    for scores, theta in cases():
        expected = reference_cached_detect(scores, theta, window)
        got = detection_rule(scores, theta, window)
        assert got.dtype == expected.dtype
        assert np.array_equal(got, expected)
        for cls in CLASSES:
            via_class = cls.cached_detect(None, scores, theta, window)
            assert via_class.dtype == expected.dtype
            assert np.array_equal(via_class, expected), cls.__name__


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("model_type,gru_rule", [("AE", "same"), ("CNN", "same"), ("GRU", "same"),
                                                 ("GRU", "legacy"), ("LIN", "same")])
def test_repo_cached_detect_unchanged(window, model_type, gru_rule):
    for scores, theta in cases(1):
        expected = reference_repo_cached_detect(scores, theta, window, model_type, gru_rule)
        got = repo_cached_detect(scores, theta, window, model_type, gru_rule)
        assert got.dtype == expected.dtype
        assert np.array_equal(got, expected)
