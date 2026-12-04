"""SHAP (DeepSHAP of the prediction of the top-error feature, as Fung et al.) on a toy
forecaster; skipped without the shap package (pip install shap)."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
pytest.importorskip("shap")

from attribution import DetectorExplainer  # noqa: E402

H, D = 5, 4


def test_shap_finds_the_manipulated_feature():
    tf.keras.utils.set_random_seed(0)
    inp = tf.keras.Input((H, D))
    model = tf.keras.Model(inp, tf.keras.layers.Dense(D)(tf.keras.layers.Flatten()(inp)))
    # each output is the mean of its own input feature over the window
    w = np.zeros((H * D, D), np.float32)
    for t in range(H):
        for j in range(D):
            w[t * D + j, j] = 1.0 / H
    model.layers[-1].set_weights([w, np.zeros(D, np.float32)])
    ex = DetectorExplainer(model, "CNN", H, seed=0)
    rng = np.random.default_rng(0)
    x = (0.01 * rng.standard_normal((80, D))).astype(np.float32)
    ex.background = np.stack([x[i - H:i] for i in range(H, 40)])
    x[60:, 2] = 3.0
    a = ex.explain("SHAP", ex.inputs(x, [62]), np.zeros((1, D), np.float32))
    assert a.shape == (1, H, D) and np.argmax(np.abs(a[0]).sum(axis=0)) == 2
