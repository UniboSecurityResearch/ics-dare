"""The interface the attack, evaluation and attribution code relies on (baselines/base.py):
causal and bounded scores, windows of exactly history + 1 rows, the alert rule score > 1."""
import numpy as np
import pytest

from baselines import ALERT_FLOOR, BASELINES, Baseline, UNKNOWN_SCORE
from baselines.base import windowed_cusum

from .synthetic import COLUMNS, anomalous_series, process

SMALL = {  # settings that keep the histories short (the defaults are exercised in test_equivalence)
    "MINMAX": {},
    "HISTOGRAM": {"window_size": 30, "unknown_slack": 10},
    "STEADYTIME": {"unknown_slack": 10},
    "AUTOREGRESSION": {"maxorder": 20, "cusum_window": 25},
    "GECO": {"cusum_window": 20},
    "ISOLATIONFOREST": {"random_state": 0, "n_estimators": 30},
}
X_TRAIN = process(1500, seed=11)
X_TEST, _ = anomalous_series(2200, seed=12)
MODELS = {kind: BASELINES[kind](**SMALL[kind]).fit(X_TRAIN, COLUMNS) for kind in BASELINES}


@pytest.mark.parametrize("kind", list(BASELINES))
def test_scores_depend_only_on_the_history_window(kind):
    model = MODELS[kind]
    h = model.history
    rng = np.random.default_rng(3)
    for r in (h + 5, 950, 1310, 1650, len(X_TEST) - 1):
        rows = np.arange(h, len(X_TEST))
        base = model.feature_scores(X_TEST, rows)
        x = X_TEST.copy()
        outside = np.ones(len(x), dtype=bool)
        outside[r - h:r + 1] = False
        x[outside] += rng.normal(0, 5, size=(outside.sum(), x.shape[1]))
        changed = model.feature_scores(x, rows)
        i = r - h
        assert np.array_equal(changed[i], base[i]), (kind, r)   # bit for bit
        # and the window itself matters (the test is not vacuous) for the stateful ones
        if h > 0 and kind not in ("MINMAX", "ISOLATIONFOREST"):
            assert not np.array_equal(changed, base)


@pytest.mark.parametrize("kind", list(BASELINES))
def test_a_window_of_history_plus_one_rows(kind):
    """attribution.DetectorExplainer scores windows of exactly history + 1 rows."""
    model = MODELS[kind]
    h = model.history
    rows = np.array([h + 1, 905, 1305, 1421, 1650, 1803])
    whole = model.feature_scores(X_TEST, rows)
    for i, r in enumerate(rows):
        window = X_TEST[r - h:r + 1]
        assert len(window) == h + 1
        one = model.feature_scores(window, np.array([h]))
        assert one.shape == (1, len(COLUMNS))
        # equal up to the rounding of the block-wise CUSUM sums (exact for the others)
        np.testing.assert_allclose(one[0], whole[i], rtol=1e-10, atol=1e-12)
        assert np.array_equal(one[0] > 1, whole[i] > 1)
    with pytest.raises(ValueError):
        model.feature_scores(X_TEST, np.array([h - 1])) if h > 0 else model.feature_scores(X_TEST, [len(X_TEST)])


@pytest.mark.parametrize("kind", list(BASELINES))
def test_scores_are_nonnegative_and_survive_float32(kind):
    model = MODELS[kind]
    rows = np.arange(model.history, len(X_TEST))
    s64 = model.feature_scores(X_TEST, rows)
    s32 = model.feature_scores(X_TEST.astype(np.float32), rows)
    assert np.array_equal(s64, s32)                    # inputs are rounded to float32 first
    assert s64.shape == (len(rows), len(COLUMNS)) and np.all(np.isfinite(s64)) and np.all(s64 >= 0)
    alert = s64 > 1
    assert alert.any(), kind                           # each detector alerts somewhere on the test series
    assert np.all(s64[alert] >= ALERT_FLOOR)           # still > 1 after model_errors_numpy's float32
    assert np.array_equal(s64.astype(np.float32) > 1, alert)
    np.testing.assert_array_equal(model.instance_scores(X_TEST, rows), s64.max(axis=1))


def test_score_scaling_of_minmax():
    model = BASELINES["MINMAX"]().fit(np.array([[0.0, 1.0], [2.0, 2.0], [1.0, 1.0]]), ["a", "b"])
    # both features have <= 10 distinct values, so err = 0; give feature a (range [0, 2]) err = 1
    model.deltas[0] = 1.0
    x = np.array([[1.0, 1.0], [2.5, 2.0], [3.0, 2.0], [3.5, 0.5], [-0.25, 2.0]])
    s = model.feature_scores(x, np.arange(5))
    np.testing.assert_allclose(s[:, 0], [0.0, 0.5, 1.0, 1.5, 0.25])   # overshoot / err; 3.0 = max + err: no alert
    assert s[2, 0] == 1.0 and not s[2, 0] > 1
    assert s[3, 1] == pytest.approx(1.5) and s[1, 1] == 0.0          # err 0: 1 + overshoot
    tiny = np.array([[0.0, np.nextafter(np.float32(2.0), np.float32(3.0))]])
    assert model.feature_scores(tiny, [0])[0, 1] >= ALERT_FLOOR        # any overshoot alerts when err == 0


def test_unknown_values_of_discrete_features():
    for kind in ("HISTOGRAM", "STEADYTIME"):
        model = MODELS[kind]
        x = X_TEST.copy()
        r = 1500
        x[r, COLUMNS.index("MODE")] = 7.0
        s = model.feature_scores(x, [r])
        assert s[0, COLUMNS.index("MODE")] == UNKNOWN_SCORE


def test_windowed_cusum_is_the_restarted_recursion():
    rng = np.random.default_rng(0)
    for window in (1, 2, 5, 13):
        for cap in (None, 1.5):
            z = rng.standard_normal((97, 3)) - 0.3
            got = windowed_cusum(z, window, None if cap is None else np.full(3, cap))
            for t in range(len(z)):
                s = np.zeros(3)
                for k in range(max(0, t - window + 1), t + 1):
                    s = np.maximum(s + z[k], 0.0)
                    if cap is not None:
                        s = np.minimum(s, cap)
                np.testing.assert_allclose(got[t], s, rtol=0, atol=1e-12)


def test_settings_and_round_trip():
    with pytest.raises(ValueError):
        BASELINES["MINMAX"](no_such_setting=1)
    assert BASELINES["HISTOGRAM"]().settings["window_size"] == 100           # IPAL's defaults
    assert BASELINES["GECO"]().settings["threshold_factor"] == 1.1
    assert BASELINES["ISOLATIONFOREST"]().settings["max_features"] == 1
    for kind, model in MODELS.items():
        d = model.to_dict()
        assert d["kind"] == kind and d["history"] == model.history and d["columns"] == COLUMNS
        if kind == "ISOLATIONFOREST":
            continue  # the forest is in the .pkl (test_store)
        again = Baseline.from_dict(d)
        rows = np.arange(model.history, len(X_TEST))
        assert np.array_equal(again.feature_scores(X_TEST, rows), model.feature_scores(X_TEST, rows))


def test_score_speed_on_a_long_series():
    """Whole-series scoring is vectorised (the benchmark of the README is on 450 000 x 51)."""
    import time
    x = np.tile(X_TEST, (20, 1))  # 44 000 rows
    for kind, model in MODELS.items():
        t = time.time()
        model.feature_scores(x, np.arange(model.history, len(x)))
        assert time.time() - t < 20, kind
