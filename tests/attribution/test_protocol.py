"""The evaluation protocol of attribution/EVALUATION.md on toy detectors (no dataset)."""
import argparse
import csv
import json

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

import attack_table  # noqa: E402
from attribution import DetectorExplainer  # noqa: E402
from attribution.properties import feature_types, is_actuator, magnitude, stage_of, stages  # noqa: E402
from attribution.protocol import (deletion_curve, deletion_summary, parse_timing, randomized_model,  # noqa: E402
                                  spearman_rows, timing_arg, timing_row, validation_rows)
from attribution.ranking import (beta_weights, ensemble, group_scores, normalise, normalised_rank,  # noqa: E402
                                 recall_at_k)

H, D = 5, 4


def mean_forecaster():
    inp = tf.keras.Input((H, D))
    return tf.keras.Model(inp, tf.keras.layers.GlobalAveragePooling1D()(inp))


def dense_forecaster(seed=0):
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input((H, D))
    z = tf.keras.layers.Flatten()(inp)
    return tf.keras.Model(inp, tf.keras.layers.Dense(D)(tf.keras.layers.Dense(8, activation="tanh")(z)))


def series(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return (1.0 + 0.01 * rng.standard_normal((n, D))).astype(np.float32)


def test_timings():
    assert timing_arg("ideal") == "early" and timing_arg("real") == "practical"
    assert timing_arg("practical+25") == "practical+25" and timing_arg("best-guess+0") == "best-guess"
    with pytest.raises(argparse.ArgumentTypeError):
        timing_arg("late")
    assert parse_timing("practical+25") == ("practical", 25)
    # forecaster with a 50-row window, attack from row 1000, detected at 1070
    assert timing_row("early", 1000, 50, 1070) == 1000
    assert timing_row("best-guess", 1000, 50, 1070) == 1050
    assert timing_row("practical", 1000, 50, 1070) == 1070
    assert timing_row("practical+25", 1000, 50, 1070) == 1095
    assert timing_row("practical", 1000, 50, None) is None
    assert timing_row("best-guess", 1000, 0, None) == 1000  # autoencoder: the window is the row
    assert validation_rows(100, 5).tolist() == list(range(80, 100))


def test_window_rows_match_inputs():
    x = np.arange(30 * D, dtype=np.float32).reshape(30, D)
    for model, kind, hist in ((mean_forecaster(), "CNN", H), (tf.keras.Sequential([tf.keras.Input((D,)),
                                                                                    tf.keras.layers.Dense(D)]),
                                                              "AE", None)):
        ex = DetectorExplainer(model, kind, hist)
        assert np.array_equal(ex.inputs(x, [12])[0], x[ex.window_rows(12)])
    assert DetectorExplainer(mean_forecaster(), "CNN", H).first_row == H  # the best-guess offset


def test_feature_properties():
    assert is_actuator("MV101") and is_actuator("P602") and is_actuator("1_MV_001_STATUS")
    assert is_actuator("2_MCV_101_CO") and is_actuator("Steam (MV)") and is_actuator("P1_FCV03D")
    assert is_actuator("P1_PP01AD") and is_actuator("STATUS_PU1")
    assert not any(is_actuator(n) for n in ("FIT101", "LIT301", "2_PIC_003_SP", "P1_B2016", "P2_SIT01", "A Feed"))
    x = np.column_stack([np.linspace(0, 1, 50), np.repeat([1.0, 2.0], 25), np.linspace(0, 5, 50)])
    assert feature_types(["FIT101", "P101", "2_MCV_101_CO"], x) == ["sensor", "categorical actuator",
                                                                    "continuous actuator"]
    assert stage_of("SWAT-CLEAN", "DPIT301") == "P3" and stage_of("SWAT", "MV101") == "P1"
    assert stage_of("WADI-CLEAN", "2A_AIT_001_PV") == "2A" and stage_of("WADI", "LEAK_DIFF_PRESSURE") is None
    assert stage_of("HAI", "P3_LCP01D") == "P3"
    assert stage_of("TEP:cons_p2s_s1", "Stripper (MV)") == "stripper" and stage_of("TEP", "A Feed") == "feed"
    assert stage_of("BATADAL", "L_T1") is None
    assert stages("BATADAL", ["L_T1", "F_PU1"]) == [None, None]
    import data_loader
    assert None not in stages("TEP", data_loader.TEP_COLUMNS)  # every TEP column has a unit
    assert magnitude(np.array([3.0, 5.0]), 1.0, 2.0) == pytest.approx(2.0)
    assert magnitude(np.array([-3.0, 0.0]), 1.0, 2.0) == pytest.approx(2.0)  # downward: largest deviation


def test_rank_metrics_and_beta_ensemble():
    assert normalised_rank(5, 50) == 0.1
    s = np.array([0.9, 0.1, 0.5, 0.3])
    assert recall_at_k(s, [0, 2], 2) == 1.0 and recall_at_k(s, [0, 1], 2) == 0.5
    labels, g = group_scores(np.array([[1.0, 5.0, 2.0, 0.0]]), ["a", "b", "a", None])
    assert labels == ["a", "b"] and g.tolist() == [[2.0, 5.0]]
    w = beta_weights(["MSE", "SM", "LEMNA"], np.array([False, True]), 2.5)
    assert w[0].tolist() == [1, 1] and w[1].tolist() == [1, 2.5] and w[2].tolist() == [1, 2.5]
    mse, sm = np.array([[3.0, 1.0]]), np.array([[1.0, 1.0]])
    plain = ensemble([mse, sm])
    weighted = ensemble([mse, sm], beta_weights(["MSE", "SM"], np.array([False, True]), 2.5))
    assert plain.tolist() == [[1.25, 0.75]] and weighted.tolist() == [[1.25, 0.25 + 2.5 * 0.5]]
    assert np.allclose(ensemble([mse, sm], [1.0, 1.0]), plain)


def test_reference_methods():
    ex = DetectorExplainer(mean_forecaster(), "CNN", H, seed=3)
    x = series()
    x[20, 1] = 5.0
    inp, obs = ex.inputs(x, [20, 21]), x[[20, 21]]
    ex.mean, ex.std = np.ones(D), np.full(D, 0.5)
    z = ex.explain("ZSCORE", inp, obs)
    assert z.shape == (2, D) and np.argmax(z[0]) == 1 and z[0, 1] == pytest.approx(8.0)
    v = ex.explain("VALUE", inp, obs)
    assert v.shape == (2, H, D) and np.argmax(np.abs(v[1]).sum(axis=0)) == 1  # row 20 is in the window of 21
    r = ex.explain("RANDOM", inp, obs)
    assert r.shape == (2, D) and not np.allclose(r[0], r[1])


def test_deletion_restores_the_score():
    ex = DetectorExplainer(mean_forecaster(), "CNN", H)
    x = series()
    x[30:, 2] += 3.0  # attack on feature 2 from row 30
    row = 33
    curve = deletion_curve(ex, x, row, [2, 0, 1, 3], 4, 30, x[29])
    assert curve.shape == (5,) and curve[1] < 0.01 * curve[0]  # deleting feature 2 removes the anomaly
    wrong = deletion_curve(ex, x, row, [0, 1, 3, 2], 3, 30, x[29])
    assert wrong[1] > 0.5 * wrong[0]
    good = deletion_summary(ex, x, [row, row + 1], np.array([[0, 0, 1, 0], [0, 0, 1, 0.0]]), [2], 3, 30, x[29])
    bad = deletion_summary(ex, x, [row], np.array([[1, 0, 0, 0.0]]), [2], 3, 30, x[29])
    assert good["deletion_at_m"] < 0.01 and good["oracle_at_m"] < 0.01 and bad["deletion_at_m"] > 0.5
    assert good["deletion_auc"] < bad["deletion_auc"] and good["rows"] == 2
    # rows before the attack stay: at row 30 only the observed row is attacked
    early = deletion_curve(ex, x, 30, [2], 1, 30, x[29])
    assert early[1] < 0.01 * early[0]


def test_randomization():
    model = dense_forecaster()
    clone = randomized_model(model, seed=5)
    assert not np.allclose(model.layers[-1].get_weights()[0], clone.layers[-1].get_weights()[0])
    x = np.random.default_rng(0).standard_normal((10, H, D)).astype(np.float32)
    assert model(x).shape == clone(x).shape
    a = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    assert spearman_rows(a, a) == pytest.approx(1.0) and spearman_rows(a, a[::-1]) == pytest.approx(-1.0)
    assert np.isnan(spearman_rows(np.ones((1, 3)), a[:1]))


def test_synthetic_benchmark():
    from tools.attribution_synthetic import synthetic_ranks
    ex = DetectorExplainer(mean_forecaster(), "CNN", H, seed=0)
    x = np.random.default_rng(0).standard_normal((60, D)).astype(np.float32)
    ranks = synthetic_ranks(ex, x, 40, ["MSE", "SM", "RANDOM"], 2.0, "prediction", "window", np.ones(D))
    # the mean forecaster's error moves only on the shifted feature: both rank it first
    assert ranks["MSE"].tolist() == [1] * D and ranks["SM"].tolist() == [1] * D
    assert ranks["RANDOM"].shape == (D,)
    both = synthetic_ranks(ex, x, 40, ["ZSCORE"], 2.0, "prediction", "window+target", np.ones(D))
    assert both["ZSCORE"].shape == (D,)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_report(tmp_path):
    from tools.attribution_report import main as report
    rng = np.random.default_rng(0)
    rows = []
    for attack in range(1, 13):
        multi = attack > 9
        feats = ["F1", "F2"] if multi else ["F1"]
        for f in feats:
            mag = float(np.exp(rng.uniform(-1, 3)))
            ftype = ["sensor", "continuous actuator", "categorical actuator"][attack % 3]
            for timing, delay in (("best-guess", ""), ("practical", attack * 15)):
                for method, rank in (("MSE", max(1, int(20 / mag))), ("SM", 1 + attack % 4)):
                    rows.append(dict(timing=timing, attack=attack, feature=f, magnitude=mag, magnitude_data=mag,
                                     multi=multi, feature_type=ftype, detected=attack % 5 != 0,
                                     detection_delay=delay if timing == "practical" else attack * 15,
                                     method=method, n_features=20, rank_first=rank, rank_mean=rank, rank_best=rank,
                                     rank_tavg=rank, stage_rank_first=1 + attack % 2, n_stages=4))
    run = tmp_path / "out" / "cnn" / "TEP" / "clean"
    _write(run / "ranks.csv", rows)
    (run / "config.json").write_text(json.dumps(dict(model="CNN-TEP", model_type="CNN", dataset="TEP",
                                                     series_name="clean")))
    _write(run / "deletion.csv", [dict(timing="practical", attack=1, method="SM", deletion_auc=0.2,
                                       deletion_at_m=0.1, oracle_at_m=0.05)])
    assert report([str(tmp_path / "out")]) == 0
    props = list(csv.DictReader(open(tmp_path / "out" / "report_properties.csv")))
    mse = next(r for r in props if r["method"] == "MSE")
    assert float(mse["magnitude_r"]) < -0.5 and float(mse["magnitude_p"]) < 0.05  # larger: better ranked
    assert mse["type_df"] == "2,12" and mse["multi_df"] == "1,13"  # 15 pairs: 9 single, 3 attacks x 2
    recall = list(csv.DictReader(open(tmp_path / "out" / "report_recall.csv")))
    sm = next(r for r in recall if r["method"] == "SM" and r["timing"] == "practical")
    assert sm["multi_attacks"] == "3" and float(sm["all_R@5"]) == 1.0
    delay = list(csv.DictReader(open(tmp_path / "out" / "report_delay.csv")))
    assert {r["timing"] for r in delay} == {"practical"} and int(delay[0]["late_only_pairs"]) > 0
    text = (tmp_path / "out" / "report.md").read_text()
    assert "## properties" in text and "## deletion" in text and "*" in text


def test_main_attribution_protocol(tmp_path, monkeypatch):
    import main_attribution
    import purification.common as common
    cols = ["FIT101", "LIT101", "MV201", "P201"]
    x_train = series(300, seed=7).astype(np.float64)
    x_test = series(400, seed=8).astype(np.float64)
    x_test[100:160, 2] = 4.0
    y = np.zeros(400)
    y[100:160] = 1
    table = [attack_table.Attack(id=1, doc=(1,), start=100, end=160, targets=("MV201",),
                                 manipulations=({"feature": "MV201", "pattern": "cons", "magnitude": 3.0},))]
    model = dense_forecaster()
    monkeypatch.setattr(common, "load_detector",
                        lambda d, **kw: (model, "CNN", H, {"best_theta": 1e9, "best_window": 1}, "CNN-TOY"))
    monkeypatch.setattr(common, "load_data", lambda ds: (x_train, x_test, y, cols))
    monkeypatch.setattr(common, "git_state", lambda: {})
    monkeypatch.setattr(attack_table, "has_table", lambda ds: True)
    monkeypatch.setattr(attack_table, "table", lambda ds: table)
    monkeypatch.setattr(attack_table, "check", lambda ds, mask: [])
    out = tmp_path / "attr"
    # theta 1e9: the model rule misses the attack; Fung et al.'s percentile rule detects it
    assert main_attribution.main(["--model-dir", "m", "--methods", "MSE", "SM", "VALUE", "ZSCORE", "RANDOM",
                                  "--timing", "early", "practical", "practical+3", "--detection", "percentile",
                                  "--samples", "6", "--deletion", "3", "--deletion-rows", "2", "--randomization",
                                  "--out", str(out)]) == 0
    config = json.load(open(out / "config.json"))
    assert config["detection_rule"]["window"] == 1 and config["detection_rule"]["theta"] < 1e9
    assert config["missed"]["practical"] == [] and config["detected"]["1"] is not None
    ranks = list(csv.DictReader(open(out / "ranks.csv")))
    p0 = {r["first_row"] for r in ranks if r["timing"] == "practical"}
    p3 = {r["first_row"] for r in ranks if r["timing"] == "practical+3"}
    assert len(p0) == 1 and int(p3.pop()) == int(p0.pop()) + 3
    assert {r["method"] for r in ranks} == {"MSE", "SM", "VALUE", "ZSCORE", "RANDOM", "ensemble", "ensemble-b2.5"}
    deletion = list(csv.DictReader(open(out / "deletion.csv")))
    assert {r["method"] for r in deletion} >= {"MSE", "SM"} and all(int(r["rows"]) <= 2 for r in deletion)
    rnd = {r["method"]: float(r["spearman"]) for r in csv.DictReader(open(out / "randomization.csv"))
           if r["timing"] == "early"}
    assert rnd["VALUE"] == pytest.approx(1.0) and rnd["ZSCORE"] == pytest.approx(1.0)  # model-independent
    summary = list(csv.DictReader(open(out / "summary.csv")))
    assert {"avg_rank", "top10", "stage_top1"} <= set(summary[0])
