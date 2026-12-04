"""attribution/ on toy Keras detectors (no dataset, no trained model needed)."""
import csv
import json

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

import attack_table  # noqa: E402
from attribution import (DetectorExplainer, aggregate, ensemble, explain_rows, first_detection,  # noqa: E402
                         fung_gflasso, normalise, rank_of, sample_rows, timing_ranks)
from attribution.lemna import FusedDesign, fit_mixture, nullified_samples, weighted_fused_lasso  # noqa: E402

H, D = 5, 4


def mean_forecaster():
    """A sequence detector predicting each feature as its mean over the window: the error
    of feature j depends only on feature j."""
    inp = tf.keras.Input((H, D))
    return tf.keras.Model(inp, tf.keras.layers.GlobalAveragePooling1D()(inp))


def nonlinear_forecaster(seed=0):
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input((H, D))
    z = tf.keras.layers.Conv1D(6, 3, activation="tanh")(inp)
    z = tf.keras.layers.Flatten()(z)
    return tf.keras.Model(inp, tf.keras.layers.Dense(D)(z))


def point_model(seed=0):
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input((D,))
    return tf.keras.Model(inp, tf.keras.layers.Dense(D, activation="tanh")(inp))


def series(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return (1.0 + 0.01 * rng.standard_normal((n, D))).astype(np.float32)


@pytest.mark.parametrize("kind", ["CNN", "AE", "LIN"])
def test_gradients_match_finite_differences(kind):
    model = point_model() if kind in ("AE", "LIN") else nonlinear_forecaster()
    ex = DetectorExplainer(model, kind, None if kind == "AE" else (1 if kind == "LIN" else H))
    x = series() + np.random.default_rng(1).standard_normal((60, D)).astype(np.float32) * 0.3
    rows = np.array([10, 20, 30])
    inp = ex.inputs(x, rows).astype(np.float64)
    obs = x[rows]
    g = ex.gradients(inp, obs)
    assert g.shape == inp.shape == (3, ex.length, D)
    eps = 1e-3
    for i in range(3):
        for t in range(ex.length):
            for j in range(D):
                up, dn = inp[i:i + 1].copy(), inp[i:i + 1].copy()
                up[0, t, j] += eps
                dn[0, t, j] -= eps
                fd = (ex.score(up, obs[i:i + 1]) - ex.score(dn, obs[i:i + 1]))[0] / (2 * eps)
                assert g[i, t, j] == pytest.approx(fd, rel=2e-2, abs=2e-4)


def test_input_geometry():
    x = np.arange(20 * D, dtype=np.float32).reshape(20, D)
    assert np.array_equal(DetectorExplainer(mean_forecaster(), "CNN", H).inputs(x, [7])[0], x[2:7])
    assert np.array_equal(DetectorExplainer(point_model(), "LIN", 1).inputs(x, [7])[0], x[6:7])
    assert np.array_equal(DetectorExplainer(point_model(), "AE", None).inputs(x, [7])[0], x[7:8])
    with pytest.raises(ValueError):
        DetectorExplainer(mean_forecaster(), "CNN", H).inputs(x, [3])


def test_integrated_gradients_completeness():
    """Sum of IG attributions = score(x) - score(baseline) (the observed row fixed)."""
    ex = DetectorExplainer(nonlinear_forecaster(), "CNN", H)
    x = series() + np.random.default_rng(2).standard_normal((60, D)).astype(np.float32) * 0.5
    inp = ex.inputs(x, [30])
    obs = x[[30]]
    base = np.zeros((H, D), np.float32)
    attr = ex.integrated_gradients(inp, obs, steps=2000, baseline=base)
    expected = ex.score(inp, obs)[0] - ex.score(base[None], obs)[0]
    assert attr.sum() == pytest.approx(expected, rel=1e-2)


def test_expected_gradients_completeness_in_expectation():
    ex = DetectorExplainer(nonlinear_forecaster(), "CNN", H, seed=3)
    x = series() + np.random.default_rng(4).standard_normal((60, D)).astype(np.float32) * 0.5
    inp, obs = ex.inputs(x, [30]), x[[30]]
    base = np.zeros((H, D), np.float32)
    ex.background = base[None]  # one baseline: EG is IG with a random interpolation point
    attr = ex.expected_gradients(inp, obs, samples=8000)
    expected = ex.score(inp, obs)[0] - ex.score(base[None], obs)[0]
    assert attr.sum() == pytest.approx(expected, rel=5e-2)


def test_saliency_is_gradient_times_input():
    ex = DetectorExplainer(nonlinear_forecaster(), "CNN", H)
    x = series()
    inp, obs = ex.inputs(x, [20, 21]), x[[20, 21]]
    assert np.allclose(ex.saliency(inp, obs), ex.gradients(inp, obs) * inp)


def attacked_series():
    """Feature 2 jumps to 4 two rows before the explained row 30 and stays there."""
    x = series()
    x[28:, 2] = 4.0
    return x


@pytest.mark.parametrize("method", ["MSE", "SM", "SG", "IG", "EG", "LEMNA"])
def test_methods_find_the_manipulated_feature(method):
    ex = DetectorExplainer(mean_forecaster(), "CNN", H, seed=0)
    benign = ex.inputs(series(seed=5), np.arange(H, 60))
    ex.baseline, ex.background = benign.mean(axis=0), benign
    attr = explain_rows(ex, attacked_series(), [30], [method])[method]
    assert rank_of(aggregate(attr)[0], 2) == 1


def test_lemna_fung_shapes():
    ex = DetectorExplainer(mean_forecaster(), "CNN", H, seed=0)
    attr = explain_rows(ex, attacked_series(), [30, 31], ["LEMNA-FUNG"])["LEMNA-FUNG"]
    assert attr.shape == (2, H, D) and np.all(np.isfinite(attr))


def test_nullified_samples():
    rng = np.random.default_rng(0)
    x = np.ones((4, 3))
    xs = nullified_samples(x, 50, rng)
    assert xs.shape == (51, 4, 3) and np.array_equal(xs[0], x)
    zeros = (xs[1:] == 0).reshape(50, -1).sum(axis=1)
    assert zeros.min() >= 1 and zeros.max() <= 12 and set(np.unique(xs)) <= {0.0, 1.0}


def test_fused_lasso_is_optimal():
    """The reparametrised solution beats every small move of the coefficients, and a
    large penalty makes the coefficients of a feature equal over time."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((60, 5, 2))
    beta_true = np.array([[1.0, 0.0]] * 3 + [[1.0, 2.0]] * 2)
    y = (x * beta_true).sum(axis=(1, 2)) + 0.3 + 0.01 * rng.standard_normal(60)
    w = rng.uniform(0.2, 1.0, 60)
    lam = 0.5
    design = FusedDesign(x)
    beta, b0, fitted = weighted_fused_lasso(design, y, w, lam)
    assert np.allclose(fitted, (x * beta).sum(axis=(1, 2)) + b0)

    def objective(bt, b):
        r = y - (x * bt).sum(axis=(1, 2)) - b
        return 0.5 * np.sum(w * r ** 2) + lam * np.abs(np.diff(bt, axis=0)).sum()

    best = objective(beta, b0)
    for _ in range(200):
        d = rng.standard_normal(beta.shape) * 1e-3
        assert objective(beta + d, b0 + rng.standard_normal() * 1e-3) >= best - 1e-6
    flat, _, _ = weighted_fused_lasso(design, y, w, 1e4)
    assert np.allclose(np.diff(flat, axis=0), 0, atol=1e-6)


def test_mixture_recovers_two_linear_regimes():
    """Samples from two linear models (y = 5 x_5 + 1 or y = 3 x_10 - 2): EM recovers both,
    and the sample from the first regime gets the first model (LEMNA's choice of the
    component of x)."""
    rng = np.random.default_rng(0)
    xs = rng.standard_normal((400, 1, 20))
    regime = rng.random(400) < 0.5
    regime[0] = True
    y = np.where(regime, 5.0 * xs[:, 0, 5] + 1.0, 3.0 * xs[:, 0, 10] - 2.0)
    betas, intercepts, z = fit_mixture(xs, y, components=2, lam=0.0, rng=np.random.default_rng(1))
    found = sorted((round(float(b[0, 5]), 2), round(float(b[0, 10]), 2), round(float(c), 2))
                   for b, c in zip(betas, intercepts))
    assert found == [(0.0, 3.0, -2.0), (5.0, 0.0, 1.0)]
    chosen = int(np.argmax(z[0]))
    assert betas[chosen][0, 5] == pytest.approx(5.0, abs=1e-6)
    assert np.mean((z[:, chosen] > 0.5) == regime) > 0.99


# pygflasso.MultiTaskGFLasso(np.identity(3), max_iter=100, tol=1e-5).fit(X, Y) as called by
# ics-anomaly-attribution: coef_.T stacked over intercept_ (computed once with pygflasso,
# which is not part of this repository)
REF_X = [[0.805, -0.54, 1.25, 1.441], [-1.451, -0.802, 0.628, 0.184], [0.483, -0.353, 1.379, 1.278],
         [0.566, 1.627, 0.968, -0.359], [0.869, -0.459, 1.378, 0.45], [0.315, -0.181, 1.723, 0.345],
         [0.072, 0.148, 1.032, 0.865], [0.913, 0.931, 2.642, 0.094]]
REF_Y = [[1.303, 1.482, 1.878], [0.758, 0.52, 1.903], [0.908, 2.679, 1.749], [3.331, 2.801, 1.249],
         [3.329, 3.219, 1.55], [1.153, 2.73, 0.559], [0.8, 0.029, 3.148], [2.659, 2.821, 3.123]]
REF_W = [[0.05918530697558292, 0.07698851289330727, -0.001958134986270871],
         [0.23467044082424127, 0.005150254611950874, 0.0],
         [0.6802019919979493, 1.2552061379792003, 0.6550297460050324],
         [-0.009065104214826095, 0.0, 0.021060752142130504],
         [0.5502020793603094, 0.02337390040136845, 0.7094873384399466]]


def test_fung_gflasso_is_the_original_computation():
    assert np.allclose(fung_gflasso(np.array(REF_X), np.array(REF_Y)), REF_W, rtol=1e-9, atol=1e-12)


def test_fung_gflasso_stays_at_the_first_gradient():
    """With a window of realistic size, the 100 steps of the original solver give a result
    proportional to X'Y: LEMNA as computed by Fung et al. measures the input values."""
    rng = np.random.default_rng(3)
    x = 0.7 + rng.standard_normal((100, 50 * 20)) * 0.05 + rng.standard_normal(50 * 20)
    y = rng.random((100, 20)) * 3
    w = fung_gflasso(x, y)
    first = np.hstack([x, np.ones((100, 1))]).T @ y
    assert np.corrcoef(w[:, 0], first[:, 0])[0, 1] > 0.999


def test_ranks():
    assert rank_of(np.array([0.1, 0.5, 0.2]), 1) == 1
    assert rank_of(np.array([0.1, 0.5, 0.2]), 0) == 3
    assert rank_of(np.zeros(4), 0) == 4  # ties count against the feature
    s = np.array([[1.0, 2.0, 0.0], [3.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    r = timing_ranks(s, 0)
    assert r == dict(rank_first=2, rank_mean=pytest.approx((2 + 1 + 3) / 3), rank_best=1, rank_tavg=1)
    assert np.allclose(normalise(s).sum(axis=1), [1, 1, 0])
    assert np.allclose(ensemble([s, 2 * s]), 2 * normalise(s))


def test_rows_and_detection():
    assert sample_rows(100, 120, 0, 150).tolist() == list(range(100, 120))  # clipped at the attack end
    assert sample_rows(100, 400, 0, 5, from_row=150).tolist() == list(range(150, 155))
    assert sample_rows(2, 30, 10, 3).tolist() == [10, 11, 12]  # not before the first scored row
    flags = np.zeros(50, bool)
    flags[[5, 23, 24]] = True
    assert first_detection(flags, 20, 30) == 23 and first_detection(flags, 30, 50) is None


def test_main_attribution_end_to_end(tmp_path, monkeypatch):
    import main_attribution
    import purification.common as common

    cols = ["FIT101", "LIT101", "MV101", "P201"]  # stages P1 and P2
    x_train = series(300, seed=7).astype(np.float64)
    x_test = series(400, seed=8).astype(np.float64)
    x_test[100:140, 2] = 4.0  # attack 1 on MV101
    x_test[250:280, 0] = 3.0  # attack 3 on FIT101, not detected (theta below)
    y = np.zeros(400)
    y[100:140] = 1
    y[250:280] = 1
    table = [attack_table.Attack(id=1, doc=(1,), start=100, end=140, targets=("MV101",),
                                 manipulations=({"feature": "MV101", "pattern": "cons", "magnitude": 3.0},)),
             attack_table.Attack(id=3, doc=(3,), start=250, end=280, targets=("FIT101",),
                                 manipulations=({"feature": "FIT101", "pattern": "cons", "magnitude": 2.0},)),
             # like HAI attacks on points that are not recorded: no ground truth, not explained
             attack_table.Attack(id=5, doc=(5,), start=320, end=330, attack_points=("P2_SCO",))]
    model = mean_forecaster()
    monkeypatch.setattr(common, "load_detector",
                        lambda d, **kw: (model, "CNN", H, {"best_theta": 1.5, "best_window": 1}, "CNN-TOY"))
    monkeypatch.setattr(common, "load_data", lambda ds: (x_train, x_test, y, cols))
    monkeypatch.setattr(common, "git_state", lambda: {})
    monkeypatch.setattr(attack_table, "has_table", lambda ds: True)
    monkeypatch.setattr(attack_table, "table", lambda ds: table)
    monkeypatch.setattr(attack_table, "check", lambda ds, mask: [])

    out = tmp_path / "attr"
    assert main_attribution.main(["--model-dir", "models/toy", "--methods", "MSE", "SM", "IG", "LEMNA",
                                  "--samples", "10", "--lemna-rows", "4", "--out", str(out), "--batch", "64"]) == 0
    ranks = list(csv.DictReader(open(out / "ranks.csv")))
    early = {(r["attack"], r["method"]): r for r in ranks if r["timing"] == "early"}
    assert early[("1", "MSE")]["rank_first"] == "1" and early[("1", "SM")]["rank_first"] == "1"
    assert early[("3", "MSE")]["rank_first"] == "1"
    # MV101 is an actuator; continuous here (the toy training file is noise)
    assert early[("1", "MSE")]["feature_type"] == "continuous actuator" and early[("3", "MSE")]["feature_type"] == "sensor"
    assert early[("1", "MSE")]["stage"] == "P1" and early[("1", "MSE")]["stage_rank_first"] == "1"
    assert early[("1", "MSE")]["detected"] == "True" and early[("3", "MSE")]["detected"] == "False"
    assert float(early[("1", "MSE")]["magnitude_data"]) > 100  # 3 above a series of std 0.01
    assert {r["method"] for r in ranks} == {"MSE", "SM", "IG", "LEMNA", "ensemble", "ensemble-b2.5"}
    # best-guess: the input window (5 rows) starts at the attack start
    assert {r["first_row"] for r in ranks if r["timing"] == "best-guess"} == {"105", "255"}
    practical = [r for r in ranks if r["timing"] == "practical"]
    # attack 1 detected at its first row (error 2.25 > theta); attack 3 (error 1.0) missed
    assert {r["attack"] for r in practical} == {"1"} and practical[0]["delay"] == "0"
    config = json.load(open(out / "config.json"))
    assert config["missed"] == {"early": [], "best-guess": [], "practical": [3]}
    assert config["detection_rule"]["theta"] == 1.5
    assert config["no_ground_truth"] == [5] and "5" not in {r["attack"] for r in ranks}
    assert config["ensemble"] == ["MSE", "SM", "LEMNA"]  # Fung et al.'s average, all three requested
    with np.load(out / "scores_early.npz") as z:
        assert z["MSE/1"].shape == (10, 4) and z["rows/1"].tolist() == list(range(100, 110))
        assert z["LEMNA/1"].shape == (4, 4) and z["ensemble/1"].shape == (4, 4)  # --lemna-rows 4
    assert {r["samples"] for r in ranks if r["method"] == "LEMNA"} == {"4"}
    summary = list(csv.DictReader(open(out / "summary.csv")))
    assert {(r["timing"], r["method"]) for r in summary} >= {("early", "MSE"), ("practical", "SM")}
    assert float(summary[0]["avg_rank"]) == pytest.approx(0.25)  # rank 1 of 4 features

    # the same attack under a (fake) adversarial change: rows written back into the series
    np.savez(tmp_path / "changed_rows.npz", row_indices=np.arange(100, 140),
             adversarial_scaled=np.ones((40, 4)), sensor_cols=np.array(cols))
    out2 = tmp_path / "attr2"
    assert main_attribution.main(["--model-dir", "models/toy", "--methods", "MSE", "--ensemble",
                                  "--samples", "5", "--out", str(out2),
                                  "--series", str(tmp_path / "changed_rows.npz")]) == 0
    config = json.load(open(out2 / "config.json"))
    assert 1 in config["missed"]["practical"]  # the attack is no longer detected
    assert config["ensemble"] == []

    # the default ensemble keeps the requested ones among MSE, SM, LEMNA (two or more)
    out3 = tmp_path / "attr3"
    assert main_attribution.main(["--model-dir", "models/toy", "--methods", "MSE", "SM", "--samples", "3",
                                  "--out", str(out3), "--timing", "ideal"]) == 0  # the old name of early
    assert json.load(open(out3 / "config.json"))["ensemble"] == ["MSE", "SM"]
    out4 = tmp_path / "attr4"
    assert main_attribution.main(["--model-dir", "models/toy", "--methods", "IG", "--samples", "2",
                                  "--out", str(out4), "--timing", "ideal"]) == 0
    assert json.load(open(out4 / "config.json"))["ensemble"] == []
