"""The FM attribution of Avdalović et al. (attribution/fm.py), on toy detectors (no dataset)."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from attribution import DetectorExplainer  # noqa: E402
from attribution.fm import fm_attribution  # noqa: E402

H, D = 5, 4


def test_fm_finds_the_driving_feature():
    x = np.ones((H, D), dtype=np.float32)
    x[:, 2] = 3.0
    score = lambda w: np.square(w[:, :, 2].mean(axis=1)) + 0.01 * w[:, :, 0].mean(axis=1)
    a = np.abs(fm_attribution(score, x, np.random.default_rng(0), samples=200, epochs=200))
    assert a.shape == (D,) and np.argmax(a) == 2
    cell = np.abs(fm_attribution(score, x, np.random.default_rng(0), samples=200, epochs=200, perturbation="cell"))
    assert cell.shape == (H, D)


def test_fm_on_a_forecaster():
    inp = tf.keras.Input((H, D))
    model = tf.keras.Model(inp, tf.keras.layers.GlobalAveragePooling1D()(inp))
    ex = DetectorExplainer(model, "CNN", H, seed=0)
    x = np.ones((60, D), np.float32)
    x[30:, 2] = 4.0
    a = ex.explain("FM", ex.inputs(x, [33]), x[[33]])
    assert a.shape == (1, D) and np.argmax(a[0]) == 2
