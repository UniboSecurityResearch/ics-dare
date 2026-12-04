"""The look-back from the alarm (attribution/lookback.py), on toy series (no dataset)."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from attribution import DetectorExplainer, explain_rows  # noqa: E402
from attribution import lookback  # noqa: E402

H, D = 5, 4


def mean_forecaster():
    inp = tf.keras.Input((H, D))
    return tf.keras.Model(inp, tf.keras.layers.GlobalAveragePooling1D()(inp))


def noisy(n, seed):
    return (0.05 * np.random.default_rng(seed).standard_normal((n, D))).astype(np.float32)


def test_runs_and_onsets():
    ab = np.zeros((30, 2), bool)
    ab[5:8, 0] = ab[10:12, 0] = True      # a gap of 2 normal rows: one run from 5
    ab[20:22, 1] = True
    runs = lookback._runs(ab, gap=2)
    assert list(lookback.onsets(runs, 11, gap=2)) == [5, -1]
    assert list(lookback.onsets(runs, 21, gap=2)) == [-1, 20]   # feature 0 normal for > 2 rows
    assert list(lookback.onsets(lookback._runs(ab, gap=1), 11, gap=1)) == [10, -1]  # gap 1 splits the run


def test_lookback_puts_the_first_deviating_feature_first():
    ex = DetectorExplainer(mean_forecaster(), "CNN", H, seed=0)
    x_train = noisy(400, 0)
    ex.mean, ex.std = x_train.mean(axis=0), x_train.std(axis=0)
    x = noisy(200, 1)
    x[100:, 2] += 1.0     # the manipulated feature, from row 100
    x[120:, 0] += 3.0     # a symptom: later, larger
    lookback.setup(ex, x_train, ["LOOKBACK", "LOOKBACK-ZR"], smooth=3, gap=30)
    rows = [125, 130]
    out = explain_rows(ex, x, rows, ["MSE", "LOOKBACK", "LOOKBACK-ZR", "ZSCORE"])
    assert out["LOOKBACK"].shape == (2, D)
    assert np.argmax(out["ZSCORE"][0]) == 0   # the symptom deviates more
    assert np.argmax(out["LOOKBACK-ZR"][0]) == 2 and np.argmax(out["LOOKBACK-ZR"][1]) == 2
    assert np.argmax(out["LOOKBACK"][0]) == 2       # its error was abnormal first, within the gap
    # a gap shorter than the time since the manipulated feature's error went back to normal
    lookback.setup(ex, x_train, ["LOOKBACK"], smooth=3, gap=5)
    assert np.argmax(lookback.explain(ex, x, [125], "LOOKBACK")[0]) == 0
    with pytest.raises(ValueError):
        ex.explain("LOOKBACK", ex.inputs(x, rows), x[rows])


def test_lookback_needs_setup():
    ex = DetectorExplainer(mean_forecaster(), "CNN", H)
    x = noisy(50, 2)
    with pytest.raises(ValueError):
        lookback.explain(ex, x, [20])
