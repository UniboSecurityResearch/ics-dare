"""The cause/symptom metrics of the attack-free twin (attribution/protocol.py) and
main_attribution.py with the methods of ShaTS, CondAttr and FM, on toy detectors (no
dataset)."""
import csv
import json

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

import attack_table  # noqa: E402
from attribution import DetectorExplainer  # noqa: E402
from attribution.protocol import (cause_symptoms, context_effect, deletion_curve, twin_check,  # noqa: E402
                                  twin_decomposition)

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


def test_twin_metrics():
    ex = DetectorExplainer(mean_forecaster(), "CNN", H)
    twin = series(60, seed=5)
    x = twin.copy()
    x[30:, 2] += 3.0  # the root cause, from row 30
    x[32:, 0] += 2.0  # a symptom, from row 32
    assert twin_check(x, twin, 30) and not twin_check(x, twin, 40)
    effect = context_effect(ex, x, twin, 34, 30, np.ones(D))
    assert effect[2] == pytest.approx(3.0) and effect[0] == pytest.approx(2.0) and effect[1] == effect[3] == 0
    cs = cause_symptoms(np.array([4.0, 1.0, 2.0, 0.5]), 2, [2], effect)  # the symptom ranked first
    assert cs["n_symptoms"] == 1 and cs["symptom_best_rank"] == 1 and not cs["root_first_affected"]
    assert cs["top5_root"] == cs["top5_symptom"] == 0.25 and cs["top5_unaffected"] == 0.5
    good = cause_symptoms(np.array([1.0, 0.0, 5.0, 0.0]), 2, [2], effect)
    assert good["root_first_affected"] and good["effect_spearman"] > 0.5
    dec = twin_decomposition(ex, x, twin, 34, 30, [2], effect)
    assert dec["n_symptoms"] == 1 and dec["score_clean"] < 1e-3 and dec["score_affected"] < 1e-3
    assert dec["score_root"] < 1.0
    # the twin as the deletion reference undoes the attack exactly
    curve = deletion_curve(ex, x, 34, [2, 0], 2, 30, twin)
    assert curve[2] == pytest.approx(float(ex.score(ex.inputs(twin, [34]), twin[[34]])[0]), abs=1e-6)


def test_main_attribution_with_paper_methods_and_twin(tmp_path, monkeypatch):
    import main_attribution
    import purification.common as common
    cols = ["FIT101", "LIT101", "MV201", "P201"]
    x_train = series(400, seed=7).astype(np.float64)
    x_test = x_train.copy()
    x_test[100:160, 2] = 4.0  # the twin of the test series is the training file
    x_test[110:160, 0] += 1.0  # and the attack moves feature 0 too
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
    assert main_attribution.main(["--model-dir", "m", "--methods", "MSE", "SHATS", "CONDATTR", "FM", "STAGNN", "LOOKBACK", "LOOKBACK-ZR", "VALUE",
                                  "--timing", "best-guess", "practical", "--detection", "percentile",
                                  "--samples", "3", "--lemna-rows", "1", "--deletion", "2", "--deletion-rows", "1",
                                  "--deletion-reference", "twin", "--twin", "train",
                                  "--shats-background", "5", "--shats-subsets", "20",
                                  "--condattr-representation", "raw", "--out", str(out)]) == 0
    config = json.load(open(out / "config.json"))
    assert config["twin_used"] and list(config["not_applicable"]) == ["STAGNN"]
    ranks = list(csv.DictReader(open(out / "ranks.csv")))
    assert {r["method"] for r in ranks} == {"MSE", "SHATS", "CONDATTR", "FM", "LOOKBACK", "LOOKBACK-ZR", "VALUE"}
    assert all(r["n_symptoms"] != "" and r["root_first_affected"] in ("True", "False") for r in ranks)
    twin = list(csv.DictReader(open(out / "twin.csv")))
    assert {r["timing"] for r in twin} == {"best-guess", "practical"}
    assert all(float(r["score_clean"]) < 1.0 for r in twin)
    assert {r["reference"] for r in csv.DictReader(open(out / "deletion.csv"))} == {"twin"}
    # no twin for a series that differs before the attack
    x_test[:50, 1] += 0.5
    out2 = tmp_path / "attr2"
    assert main_attribution.main(["--model-dir", "m", "--methods", "MSE", "--timing", "best-guess", "--detection",
                                  "percentile", "--samples", "2", "--twin", "train", "--out", str(out2)]) == 0
    assert not json.load(open(out2 / "config.json"))["twin_used"] and not (out2 / "twin.csv").exists()


def test_report_cause_and_twin_tables():
    from tools.attribution_report import cause, twin
    rows = [dict(model_type="CNN", timing="practical", method="SM", n_symptoms="3", symptom_best_rank="1",
                 root_first_affected="False", rank_first="4", top5_root="0.2", top5_symptom="0.6",
                 top5_unaffected="0.2", effect_spearman="0.5"),
            dict(model_type="CNN", timing="practical", method="SM", n_symptoms="0", symptom_best_rank="",
                 root_first_affected="True", rank_first="1", top5_root="0.2", top5_symptom="0",
                 top5_unaffected="0.8", effect_spearman="nan"),
            dict(model_type="CNN", timing="practical", method="MSE", n_symptoms="", rank_first="2")]
    t = cause(rows, ["model_type"])
    assert len(t) == 1 and t[0]["method"] == "SM" and t[0]["pairs"] == 2
    assert t[0]["root_first_affected"] == 0.5 and t[0]["symptom_best_rank"] == 1 and t[0]["effect_spearman"] == 0.5
    tw = twin([dict(model_type="CNN", timing="practical", n_symptoms="3", effect_root="2", effect_max_symptom="5",
                    score_root="1.1", score_symptoms="0.5", score_affected="0.2", score_clean="0.1"),
               dict(model_type="CNN", timing="practical", n_symptoms="1", effect_root="3", effect_max_symptom="1",
                    score_root="0.7", score_symptoms="0.9", score_affected="0.4", score_clean="0.3")], ["model_type"])
    assert tw[0]["attacks"] == 2 and tw[0]["symptom_larger"] == 0.5 and tw[0]["root_undo_raises"] == 0.5
    assert tw[0]["score_root"] == pytest.approx(0.9)
