"""The port against IPAL's original detectors (no IPAL needed: data/ holds their outputs).

tests/baselines/make_ipal_reference.py trained IPAL's classes (commit 0d71866) on the
synthetic training series of data/ipal_reference.npz and recorded, for every row of the
test series, IPAL's alert, the features it raised alerts on and the CUSUM of
Autoregression and GeCo. Here the port is fitted on the same series and must give the
same alerts on every row it scores (rows >= history).
"""
import json
import os

import numpy as np
import pytest

from baselines import BASELINES

HERE = os.path.dirname(os.path.abspath(__file__))
REF = np.load(os.path.join(HERE, "data", "ipal_reference.npz"))
META = json.load(open(os.path.join(HERE, "data", "ipal_reference.json")))
COLUMNS = META["columns"]
X_TRAIN = REF["x_train"].astype(np.float64)
X_TEST = REF["x_test"].astype(np.float64)


def fitted(kind, **settings):
    return BASELINES[kind](**settings).fit(X_TRAIN, COLUMNS)


@pytest.mark.parametrize("kind", ["MINMAX", "HISTOGRAM", "STEADYTIME"])
def test_alerts_equal_ipal(kind):
    model = fitted(kind)
    rows = np.arange(model.history, len(X_TEST))
    scores = model.feature_scores(X_TEST, rows)
    ipal_features = REF[f"{kind}/features"][rows]
    assert np.array_equal(scores > 1, ipal_features)                       # feature by feature
    assert np.array_equal(scores.max(axis=1) > 1, REF[f"{kind}/rows"][rows])  # IPAL's alarm of the row
    assert ipal_features.sum() >= 5 and (~ipal_features).sum() > 0         # the comparison is not void
    assert np.all(scores >= 0)


def test_isolation_forest_equals_ipal_and_sklearn():
    model = fitted("ISOLATIONFOREST", random_state=META["if_random_state"])
    rows = np.arange(len(X_TEST))
    scores = model.feature_scores(X_TEST, rows)
    alarm = scores.max(axis=1) > 1
    assert np.array_equal(alarm, model.forest.predict(X_TEST) == -1)  # IPAL's rule, whatever the version
    assert np.all(scores == scores[:, :1])                              # one decision per row
    # the same seed grows the same forest under scikit-learn 1.2.2 (cluster) and 1.9.1 (reference)
    import sklearn
    assert np.array_equal(alarm, REF["ISOLATIONFOREST/rows"]), (
        f"scikit-learn {sklearn.__version__} grew another forest than {META['sklearn']} of the reference")


def test_geco_equations_and_alerts_equal_ipal():
    model = fitted("GECO")
    ci = model.to_dict()["state"]["CI"]
    for sensor, ref in META["GECO"].items():
        mine = ci[sensor]
        # the search selects the same equation; closed-form least squares vs curve_fit
        assert (mine["equation"], mine["combination"]) == (ref["equation"], ref["combination"])
        np.testing.assert_allclose(mine["parameters"], ref["parameters"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose([mine["drift"], mine["threshold"]], [ref["drift"], ref["threshold"]], rtol=1e-6)
    rows = np.arange(model.history, len(X_TEST))
    scores = model.feature_scores(X_TEST, rows)
    assert np.array_equal(scores > 1, REF["GECO/features"][rows])
    assert np.array_equal(scores.max(axis=1) > 1, REF["GECO/rows"][rows])
    # the bounded CUSUM is IPAL's wherever IPAL's was zero within the window (else a lower bound)
    ipal = REF["GECO/cusum"]
    mine = model.cusum(X_TEST, rows)
    w = model.window
    zero = np.array([np.any(ipal[r - w:r + 1] == 0, axis=0) for r in rows])
    np.testing.assert_allclose(mine[zero], ipal[rows][zero], rtol=1e-4, atol=1e-5)
    assert np.all(mine <= ipal[rows] + 1e-5)


def test_geco_curve_fit_solver_selects_the_same_equations():
    pytest.importorskip("scipy")
    model = fitted("GECO", solver="curve_fit")
    ci = model.to_dict()["state"]["CI"]
    for sensor, ref in META["GECO"].items():
        assert (ci[sensor]["equation"], ci[sensor]["combination"]) == (ref["equation"], ref["combination"])
        # bit for bit with the reference's scipy; other versions stop curve_fit elsewhere
        np.testing.assert_allclose(ci[sensor]["parameters"], ref["parameters"], rtol=1e-4, atol=1e-5)


def test_autoregression_model_and_cusum_equal_ipal():
    model = fitted("AUTOREGRESSION")
    for j, c in enumerate(COLUMNS):
        ref = META["AUTOREGRESSION"][c]
        assert len(model.coeffs[j]) == len(ref["AR"])            # the order chosen by BIC
        np.testing.assert_allclose(model.coeffs[j], ref["AR"], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(model.delta[j], ref["delta"], rtol=1e-9)
        assert model.first_n == ref["firstN"]
    rows = np.arange(model.history, len(X_TEST))
    ipal = REF["AUTOREGRESSION/cusum"]                            # IPAL never decides: compare the CUSUM
    mine = model.cusum(X_TEST, rows)
    w = model.settings["cusum_window"]
    zero = np.array([np.any(ipal[r - w:r + 1] == 0, axis=0) for r in rows])
    assert zero.sum() > 1000
    np.testing.assert_allclose(mine[zero], ipal[rows][zero], rtol=1e-9, atol=1e-9)
    assert np.all(mine <= ipal[rows] + 1e-9)
    scores = model.feature_scores(X_TEST, rows)
    assert np.array_equal(scores > 1, mine > model.tau)          # the port's rule: CUSUM above tau


def test_reference_alerts_cover_each_manipulation():
    """Each detector of the reference catches the manipulation made for it."""
    y = REF["y_test"]
    assert REF["MINMAX/rows"][300:330].all() and REF["MINMAX/rows"][400:405].all()
    assert REF["HISTOGRAM/features"][600:760, COLUMNS.index("P101")].any()
    assert REF["STEADYTIME/features"][900:1400, COLUMNS.index("MODE")].any()
    assert REF["GECO/features"][1400:1500, COLUMNS.index("FIT101")].any()
    assert REF["ISOLATIONFOREST/rows"][1800:1806].all()
    ait = REF["AUTOREGRESSION/cusum"][:, COLUMNS.index("AIT201")]
    assert ait[1600:1700].max() > 2 * ait[1500:1600].max()
    assert y.any() and not y.all()
