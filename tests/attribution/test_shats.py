"""ShaTS (attribution/shats.py) and its detector, the BiLSTM classifier
(detector/bilstm.py, main_train_classifier.py), on toy data (no dataset)."""
import json

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from attribution import DetectorExplainer  # noqa: E402
from attribution import shats  # noqa: E402
from attribution.shats import estimate_m, generate_subsets, group_shapley  # noqa: E402

H, D = 5, 4


def mean_forecaster():
    inp = tf.keras.Input((H, D))
    return tf.keras.Model(inp, tf.keras.layers.GlobalAveragePooling1D()(inp))


def series(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return (1.0 + 0.01 * rng.standard_normal((n, D))).astype(np.float32)


def test_coalitions_are_valid_pairs():
    pairs, subsets = generate_subsets(6, 12, np.random.default_rng(0))
    assert len(set(subsets)) == len(subsets)
    for (g, size), (with_, without) in pairs.items():
        assert len(with_) == len(without) >= 1
        for wi, wo in zip(with_, without):
            assert g not in wo and len(wo) == size and tuple(sorted(wo + (g,))) == tuple(wi)
            assert tuple(wi) in subsets and tuple(wo) in subsets
    assert estimate_m(6, 1) >= 1 and estimate_m(6, 200) >= estimate_m(6, 1)


def test_group_shapley_is_exact_for_an_additive_value():
    rng = np.random.default_rng(1)
    a = np.array([1.0, -2.0, 0.5, 3.0])
    value = lambda w: np.sum(w.sum(axis=1) * a, axis=1)  # additive over the feature groups
    x = rng.standard_normal((H, D))
    support = rng.standard_normal((3, H, D))
    phi = group_shapley(value, x, support, [[j] for j in range(D)], 8, rng)
    assert np.allclose(phi, a * (x.sum(axis=0) - support.sum(axis=1).mean(axis=0)))


def test_shats_finds_the_manipulated_feature_of_a_forecaster():
    ex = DetectorExplainer(mean_forecaster(), "CNN", H, seed=0)
    x_train = series(200, seed=3)
    x = series(60, seed=4)
    x[30:, 2] = 4.0
    ex.theta = 0.05
    shats.setup(ex, x_train, background=6, subsets=30)
    assert ex.shats_background.shape == (6, H + 1, D)  # contexts: the window and the observed row
    inp, obs = ex.inputs(x, [33]), x[[33]]
    a = ex.explain("SHATS", inp, obs)
    assert a.shape == (1, D) and np.all(a >= 0) and np.argmax(a[0]) == 2
    ex.shapley_output = "score"
    assert np.argmax(ex.explain("SHATS", inp, obs)[0]) == 2
    ex.theta, ex.shapley_output = None, "probability"
    with pytest.raises(ValueError):
        ex.explain("SHATS", inp, obs)  # the anomaly probability needs the threshold


def toy_classifier_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, D)).astype(np.float32)
    y = np.zeros(n, np.float32)
    x[200:260, 1] += 4.0
    y[200:260] = 1
    return x, y


def test_bilstm_detector_and_shats_on_it(tmp_path):
    from detector.bilstm import StackedBiLSTM, focal_loss
    from purification.common import load_detector
    loss = focal_loss(1.0, 2.0)
    assert float(loss(tf.constant([1.0, 0.0]), tf.constant([0.9, 0.1]))) < float(loss(tf.constant([1.0, 0.0]),
                                                                                    tf.constant([0.6, 0.4])))
    x, y = toy_classifier_data()
    det = StackedBiLSTM(nI=D, history=4, units=8, epochs=8, batch_size=32, lr=0.01)
    det.create_model()
    rows = np.arange(4, len(x))
    det.train(det.windows(x, rows), y[rows], verbose=0)
    det.params.update(best_theta=0.5, best_window=1)
    det.save(str(tmp_path / "BILSTM-TOY-x"))
    assert json.load(open(tmp_path / "BILSTM-TOY-x.json"))["model_type"] == "BILSTM"
    model, model_type, history, _, _ = load_detector(str(tmp_path))
    assert model_type == "BILSTM" and history == 4
    ex = DetectorExplainer(model, model_type, history, seed=0)
    assert ex.ends_at_row and ex.classifier and ex.first_row == 4 and ex.length == 5
    inp, obs = ex.inputs(x, [230, 100]), x[[230, 100]]
    p = ex.score(inp, obs)
    assert np.allclose(p, det.probabilities(x, [230, 100]), atol=1e-5) and p[0] > 0.5 > p[1]
    with pytest.raises(ValueError):
        ex.explain("MSE", inp, obs)
    assert ex.explain("SM", inp, obs).shape == (2, 5, D)
    shats.setup(ex, x[:200], background=8, subsets=30)
    assert ex.shats_background.shape == (8, 5, D)  # the window alone: it ends at the scored row
    a = ex.explain("SHATS", inp[:1], obs[:1])  # the classifier's own probability, no threshold
    assert np.argmax(a[0]) == 1


def test_cross_fit_folds_and_resolution(tmp_path):
    import main_train_classifier as mtc
    from detector.store import resolve_cross_fit
    names = ["cons_p2s_s8", "line_m5s_s8", "csum_p3s_a3", "cons_m2s_a3", "cons_p2s_s1", "line_p2s_s2"]
    assert mtc.target("cons_p2s_s8") == "s8" and mtc.target("csum_m5s_a10") == "a10"
    folds = mtc.assign_folds(names, 2, seed=0)
    assert folds["cons_p2s_s8"] == folds["line_m5s_s8"] and folds["csum_p3s_a3"] == folds["cons_m2s_a3"]
    assert set(folds.values()) == {0, 1}
    family = tmp_path / "fam"
    for k in (0, 1):
        (family / f"fold{k}").mkdir(parents=True)
        heldout = [n for n in names if folds[n] == k]
        json.dump(dict(heldout=heldout, history=4), open(family / f"fold{k}" / "BILSTM-TEP-x.json", "w"))
    json.dump(dict(test_fold={n: f"fold{folds[n]}" for n in names}), open(family / "folds.json", "w"))
    for n in names:
        assert resolve_cross_fit(str(family), f"TEP:{n}").endswith(f"fold{folds[n]}")
    trained = next(n for n in names if folds[n] == 1)
    with pytest.raises(SystemExit):
        resolve_cross_fit(str(family / "fold0"), f"TEP:{trained}")  # fold 0 trained on it
    with pytest.raises(SystemExit):
        resolve_cross_fit(str(family), "TEP:cons_p5s_s99")
