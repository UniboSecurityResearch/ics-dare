"""A saved baseline is what detector/store.py and adversarial/io_utils.load_model_adapter
read, and the repository's scoring code gives its scores."""
import json
import os

import numpy as np
import pytest

from baselines import BASELINES, load_baseline

from .synthetic import COLUMNS, anomalous_series, process

pytest.importorskip("tensorflow")

SMALL = {"HISTOGRAM": {"window_size": 30, "unknown_slack": 10}, "STEADYTIME": {"unknown_slack": 10},
         "AUTOREGRESSION": {"maxorder": 20, "cusum_window": 25}, "GECO": {"cusum_window": 20},
         "ISOLATIONFOREST": {"random_state": 0, "n_estimators": 30}}
X_TRAIN = process(1200, seed=21)
X_TEST, _ = anomalous_series(2200, seed=22)


@pytest.mark.parametrize("kind", list(BASELINES))
def test_save_load_through_the_repository_loaders(kind, tmp_path):
    from adversarial.errors import instance_detection_scores, model_errors_numpy
    from adversarial.io_utils import load_model_adapter
    from attribution.explain import DetectorExplainer
    from detector.store import read

    model = BASELINES[kind](**SMALL.get(kind, {})).fit(X_TRAIN, COLUMNS)
    folder = tmp_path / "run"
    prefix = str(folder / f"{kind}-TOY")
    model.save(prefix, extra={"model_type": kind, "history": model.history, "best_theta": 1.0, "best_window": 1,
                              "instance_score": "max", "threshold_percentile": None})
    assert os.path.exists(prefix + ".json") and (kind != "ISOLATIONFOREST" or os.path.exists(prefix + ".pkl"))

    stored = read(str(folder))
    assert stored.is_baseline and stored.model_type == kind and stored.history == model.history
    assert stored.theta == 1.0 and stored.window == 1 and stored.instance_score == "max_mse"
    assert stored.model_path == prefix + ".json"

    adapter = load_model_adapter(stored.model_path)
    loaded = adapter.predictor
    assert type(loaded) is type(model) and loaded.history == model.history and loaded.columns == COLUMNS
    assert type(load_baseline(prefix)) is type(model)

    rows = np.arange(model.history, len(X_TEST), dtype=np.int64)
    expected = model.feature_scores(X_TEST, rows)
    np.testing.assert_array_equal(loaded.feature_scores(X_TEST, rows), expected)
    # the attack / evaluation path: float32 series, float32 errors, max over the features
    errors = model_errors_numpy(adapter, X_TEST.astype(np.float32), kind, rows, stored.history, 0, 4096)
    assert errors.dtype == np.float32 and errors.shape == expected.shape
    np.testing.assert_array_equal(instance_detection_scores(errors, stored.instance_score) > stored.theta,
                                  expected.max(axis=1) > 1)
    # the attribution path: windows of history + 1 rows (float32), scored on their last row
    explainer = DetectorExplainer(loaded, kind, stored.history)
    some = rows[::397]
    inp = explainer.inputs(X_TEST, some)
    assert inp.shape == (len(some), model.history + 1, len(COLUMNS))
    np.testing.assert_allclose(explainer.errors(inp, X_TEST[some]), expected[::397], rtol=1e-10, atol=1e-12)


def test_isolation_forest_needs_its_pkl(tmp_path):
    model = BASELINES["ISOLATIONFOREST"](random_state=0, n_estimators=10).fit(X_TRAIN, COLUMNS)
    prefix = str(tmp_path / "ISOLATIONFOREST-TOY")
    model.save(prefix)
    os.remove(prefix + ".pkl")
    with pytest.raises(FileNotFoundError):
        load_baseline(prefix)


def test_json_is_plain_json(tmp_path):
    for kind in BASELINES:
        model = BASELINES[kind](**SMALL.get(kind, {})).fit(X_TRAIN, COLUMNS)
        prefix = str(tmp_path / kind)
        model.save(prefix)
        text = open(prefix + ".json").read()
        assert "NaN" not in text and "Infinity" not in text
        record = json.loads(text)
        assert record["baseline"]["kind"] == kind and record["baseline"]["settings"] == model.settings
