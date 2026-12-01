"""main_train_baseline.py end to end on a tiny synthetic dataset (the loaders are faked)."""
import json
import os
import pickle

import numpy as np
import pytest

from .synthetic import COLUMNS, anomalous_series, process

pytest.importorskip("tensorflow")

X_TRAIN = process(1500, seed=31)
X_TEST, Y_TEST = anomalous_series(2200, seed=32)
REQUIRED = {"baseline", "model_type", "history", "best_theta", "best_window", "instance_score",
            "threshold_percentile", "final_f1", "final_precision", "final_recall", "final_fpr", "dataset", "columns"}


@pytest.fixture
def repo_dir(tmp_path, monkeypatch):
    """Run in an empty folder (models/ is created there) with the data loaders faked."""
    import data_loader
    import purification.common as common
    monkeypatch.chdir(tmp_path)
    calls = {"load_data": 0, "train": 0}

    def load_data(dataset):
        calls["load_data"] += 1
        return X_TRAIN.copy(), X_TEST.copy(), Y_TEST.astype(float), list(COLUMNS)

    def load_train_data(dataset, **kw):  # fits and saves the scaler in the real loader
        calls["train"] += 1
        os.makedirs("models", exist_ok=True)
        with open(f"models/{data_loader.base_dataset(dataset)}_scaler.pkl", "wb") as fd:
            pickle.dump("scaler", fd)
        return X_TRAIN.copy(), list(COLUMNS)

    monkeypatch.setattr(common, "load_data", load_data)
    monkeypatch.setattr(data_loader, "load_train_data", load_train_data)
    monkeypatch.setattr(data_loader, "load_test_data", lambda dataset, **kw: (X_TEST.copy(), Y_TEST.astype(float),
                                                                            list(COLUMNS)))
    return tmp_path, calls


def check_folder(folder, kind, dataset):
    from adversarial.errors import instance_detection_scores, model_errors_numpy
    from adversarial.io_utils import load_model_adapter
    from detector.store import read
    record = json.load(open(os.path.join(folder, f"{kind}-{dataset}.json")))
    assert REQUIRED <= set(record)
    assert record["model_type"] == kind and record["dataset"] == dataset and record["columns"] == COLUMNS
    assert record["instance_score"] == "max" and record["baseline"]["history"] == record["history"]
    stored = read(folder)
    assert stored.is_baseline and stored.model_type == kind and stored.history == record["history"]
    assert stored.instance_score == "max_mse" and stored.theta == record["best_theta"]
    adapter = load_model_adapter(stored.model_path)
    rows = np.arange(stored.history, len(X_TEST))
    errors = model_errors_numpy(adapter, X_TEST.astype(np.float32), kind, rows, stored.history, 0, 4096)
    assert np.isfinite(instance_detection_scores(errors, stored.instance_score)).all()
    return record


@pytest.mark.parametrize("kind", ["MINMAX", "HISTOGRAM", "ISOLATIONFOREST"])
def test_native_operating_point(kind, repo_dir):
    import main_train_baseline
    tmp, calls = repo_dir
    # no scaler yet: data_loader fits and saves it, then the test file is loaded
    assert main_train_baseline.main([kind, "SWAT-CLEAN", "--run_name", "ipal"]) == 0
    assert calls == {"load_data": 0, "train": 1}
    record = check_folder(str(tmp / "models" / "ipal"), kind, "SWAT-CLEAN")
    assert record["best_theta"] == 1.0 and record["best_window"] == 1 and record["threshold_percentile"] is None
    assert os.path.exists(tmp / "models" / "ipal" / f"{kind}-SWAT-CLEAN.pkl") == (kind == "ISOLATIONFOREST")

    # the metrics are main_train's on the final part, recomputed here from the decisions
    import splits
    from baselines import load_baseline
    from detector.detector import detection_rule
    model = load_baseline(str(tmp / "models" / "ipal" / f"{kind}-SWAT-CLEAN"))
    start, end = splits.bounds("SWAT-CLEAN", len(X_TEST)).part("final")
    part = X_TEST[start:end]
    rows = np.arange(model.history, len(part))
    yhat = detection_rule(model.feature_scores(part, rows).max(axis=1), 1.0, 1).astype(int)
    y = Y_TEST[start:end][rows].astype(int)
    tp, fp, fn = np.sum(yhat & y), np.sum(yhat & (1 - y)), np.sum((1 - yhat) & y)
    if tp:
        assert record["final_precision"] == pytest.approx(tp / (tp + fp))
        assert record["final_recall"] == pytest.approx(tp / (tp + fn))
    assert record["final_fpr"] == pytest.approx(fp / np.sum(y == 0))


def test_tuned_operating_point_and_saved_scaler(repo_dir):
    import main_train_baseline
    tmp, calls = repo_dir
    os.makedirs("models", exist_ok=True)
    with open("models/SWAT-CLEAN_scaler.pkl", "wb") as fd:  # a saved scaler: load_data is used
        pickle.dump("scaler", fd)
    assert main_train_baseline.main(["minmax", "SWAT-CLEAN", "--run-name", "tuned", "--tune",
                                     "--setting", "threshold=0.5", "--setting", "discrete_threshold=5"]) == 0
    assert calls == {"load_data": 1, "train": 0}
    record = check_folder(str(tmp / "models" / "tuned"), "MINMAX", "SWAT-CLEAN")
    assert record["operating_point"] == "tuned" and record["threshold_percentile"] is not None
    assert record["baseline"]["settings"] == {"threshold": 0.5, "discrete_threshold": 5}
    assert record["fit_rows"] == len(X_TRAIN) - int(np.ceil(0.2 * len(X_TRAIN)))
    assert record["best_window"] in (1, 3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
    assert record["tune_fpr"] <= 0.05


def test_bad_arguments(repo_dir):
    import main_train_baseline
    with pytest.raises(SystemExit):
        main_train_baseline.main(["MINMAX", "SWAT-CLEAN", "--setting", "nonsense=1"])
    with pytest.raises(SystemExit):
        main_train_baseline.main(["NOT-A-BASELINE", "SWAT-CLEAN"])
