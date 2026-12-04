"""STA-GNN (detector/stagnn.py) and its explanation (attribution/stagnn.py), on toy data
(no dataset)."""
import json

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from attribution import DetectorExplainer  # noqa: E402

W, D = 6, 7


def wave(n=500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None]
    return (np.sin(t / 7 + np.arange(D)) + 0.05 * rng.standard_normal((n, D))).astype(np.float32)


def test_core_shapes_causality_and_sparsity():
    from detector.stagnn import build_stagnn, graphs
    model = build_stagnn(W, D, dim=16, heads=4, topk=3)
    x = wave(40)
    windows = np.stack([x[i:i + W] for i in range(10)])
    pred, att, sim = graphs(model, windows)
    assert pred.shape == (10, D) and att.shape == sim.shape == (10, D, D)
    assert np.allclose(att.sum(axis=-1), 1.0, atol=1e-5)
    assert np.all((att > 1e-6).sum(axis=-1) <= 3 * 4)  # top-3 per head, 4 heads averaged
    assert np.allclose(pred, model.predict(windows, verbose=0), atol=1e-5)
    # causal temporal attention: changing the last row changes the output, the model is not constant
    changed = windows.copy()
    changed[:, -1] += 1.0
    assert not np.allclose(model.predict(changed, verbose=0), pred)


def test_stagnn_detector_trains_saves_and_explains(tmp_path):
    from detector.stagnn import STAGNN
    from purification.common import load_detector
    x = wave()
    det = STAGNN(nI=D, history=W, dim=16, heads=4, topk=3, lr=3e-3)
    det.create_model()
    idx = np.arange(W, 450)
    before = det.reconstruction_errors(x, batches=True).mean()
    det.train_by_idx(x, idx[:350], idx[350:], batch_size=32, epochs=4, steps_per_epoch=20, validation_steps=3,
                     verbose=0)
    errors = det.reconstruction_errors(x, batches=True)
    assert errors.shape == (len(x) - W, D) and errors.mean() < before
    det.params.update(best_theta=1.0, best_window=1)
    det.save(str(tmp_path / "STAGNN-TOY-x"))
    assert json.load(open(tmp_path / "STAGNN-TOY-x.json"))["model_type"] == "STAGNN"
    model, model_type, history, _, _ = load_detector(str(tmp_path))
    assert model_type == "STAGNN" and history == W
    ex = DetectorExplainer(model, model_type, history, seed=0)
    rows = [100, 200]
    inp, obs = ex.inputs(x, rows), x[rows]
    assert np.allclose(ex.errors(inp, obs), errors[np.array(rows) - W], rtol=1e-4, atol=1e-6)
    assert np.allclose(ex.explain("STAGNN", inp, obs), ex.explain("MSE", inp, obs))
    assert ex.explain("SM", inp, obs).shape == (2, W, D)
    from attribution.stagnn import anomalous_subgraph, graphs
    att, sim = graphs(ex, inp)
    top, edges = anomalous_subgraph(att[0], ex.errors(inp, obs)[0], nodes=2, edges=3)
    assert len(top) == 2 and len(edges) == 6 and all(e[0] != e[1] for e in edges)
    from attribution.protocol import instance_scores
    scores = instance_scores(model, model_type, history, "mean_mse", x, 256)
    assert np.isnan(scores[:W]).all() and np.allclose(scores[rows], ex.score(inp, obs), rtol=1e-4)


def test_stagnn_method_only_for_stagnn():
    inp = tf.keras.Input((W, D))
    model = tf.keras.Model(inp, tf.keras.layers.GlobalAveragePooling1D()(inp))
    ex = DetectorExplainer(model, "CNN", W)
    x = wave(40)
    with pytest.raises(ValueError):
        ex.explain("STAGNN", ex.inputs(x, [20]), x[[20]])
