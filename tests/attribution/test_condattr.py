"""CondAttr (attribution/condattr.py) and its detector, the temporal VAE
(detector/timevae.py), on toy data (no dataset)."""
import json

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from attribution import DetectorExplainer  # noqa: E402
from attribution import condattr  # noqa: E402
from attribution.condattr import Retriever, anomaly_probability  # noqa: E402

H, D = 5, 4


def mean_forecaster():
    inp = tf.keras.Input((H, D))
    return tf.keras.Model(inp, tf.keras.layers.GlobalAveragePooling1D()(inp))


def series(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return (1.0 + 0.01 * rng.standard_normal((n, D))).astype(np.float32)


def test_anomaly_probability():
    p = anomaly_probability(np.array([0.0, 1.0, 2.0, 1e9]), 1.0)
    assert p[1] == pytest.approx(0.5) and p[0] < 0.01 and p[2] > 0.99 and p[3] == pytest.approx(1.0)


def test_retriever_raw_returns_the_nearest_windows():
    bank = np.stack([np.full((H, D), float(v), np.float32) for v in range(10)])
    near = Retriever(bank, "raw").nearest(np.full((H, D), 6.2, np.float32), k=2)
    assert sorted(float(w[0, 0]) for w in near) == [6.0, 7.0]


def test_condattr_finds_the_manipulated_feature_of_a_forecaster():
    ex = DetectorExplainer(mean_forecaster(), "CNN", H, seed=0)
    x_train = series(200, seed=3)
    x = series(60, seed=4)
    x[30:, 2] = 4.0
    ex.theta = 0.05
    condattr.setup(ex, x_train, "TOY", representation="raw", stride=2)
    a = ex.explain("CONDATTR", ex.inputs(x, [33]), x[[33]])
    assert a.shape == (1, D) and np.all(a >= 0) and np.argmax(a[0]) == 2


def wave(n=500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None]
    return (np.sin(t / 5 + np.arange(D)) + 0.05 * rng.standard_normal((n, D))).astype(np.float32)


def test_temporal_vae_detector(tmp_path):
    from detector.timevae import TemporalVAE, build_time_vae
    from purification.common import load_detector
    _, _, model = build_time_vae(16, D)
    assert model.output_shape == (None, 16, D)
    x = wave()
    det = TemporalVAE(nI=D, history=15, stride=2, patience=5, lr=3e-3)
    det.create_model()
    idx = np.arange(15, 400)
    det.train_by_idx(x, idx[:300], idx[300:], use_callbacks=True, batch_size=32, epochs=30, verbose=0)
    errors = det.reconstruction_errors(x)
    assert errors.shape == (len(x) - 15, D)
    det.params.update(best_theta=1.0, best_window=1)
    det.save(str(tmp_path / "TVAE-TOY-x"))
    assert json.load(open(tmp_path / "TVAE-TOY-x.json"))["model_type"] == "TVAE"
    model, model_type, history, _, _ = load_detector(str(tmp_path))
    ex = DetectorExplainer(model, model_type, history, seed=0)
    assert ex.ends_at_row and ex.window_model and ex.first_row == 15 and ex.length == 16
    rows = [100, 450]
    inp, obs = ex.inputs(x, rows), x[rows]
    assert np.allclose(ex.score(inp, obs), errors[np.array(rows) - 15].mean(axis=1), rtol=1e-4)
    # an anomaly in feature 3: the score grows and MSE points at it
    xa = x.copy()
    xa[440:, 3] += 3.0
    inp_a = ex.inputs(xa, [450])
    assert ex.score(inp_a, xa[[450]])[0] > 3 * ex.score(inp[1:], obs[1:])[0]
    assert np.argmax(ex.explain("MSE", inp_a, xa[[450]])[0]) == 3
    assert ex.explain("SM", inp_a, xa[[450]]).shape == (1, 16, D)
    # CondAttr on its own detector retrieves with the detector's encoder (no extra VAE, no cache)
    ex.theta = float(np.percentile(ex.score(ex.inputs(x, np.arange(300, 400)), x[300:400]), 99))
    condattr.setup(ex, x[:400], "TOY", representation="vae", stride=4, cache_root=str(tmp_path / "cache"))
    assert ex.retriever.codes.shape[1] == 8 and not (tmp_path / "cache").exists()
    a = ex.explain("CONDATTR", inp_a, xa[[450]])
    assert np.argmax(a[0]) == 3
