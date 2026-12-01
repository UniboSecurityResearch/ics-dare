"""From per-row arrays to IPAL messages and attack files (evaluation/adapters.py)."""
import json

import numpy as np

from evaluation import attack_ids, attacks_from_ids, evaluate_arrays, to_records, write_attacks, write_ipal
from evaluation.cli import main

MASK = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0], dtype=bool)


def test_attack_ids_number_runs():
    assert attack_ids(MASK).tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 2, 2, 0, 0, 0, 0, 3, 0]


def test_attacks_have_inclusive_ends_and_keep_ids_in_a_part():
    ids = attack_ids(MASK)
    assert attacks_from_ids(ids) == [{"id": 1, "start": 2, "end": 4}, {"id": 2, "start": 8, "end": 9},
                                     {"id": 3, "start": 14, "end": 14}]
    part = slice(3, 12)  # cuts attack 1, keeps attack 2, drops attack 3
    ts = np.arange(len(MASK))[part]
    assert attacks_from_ids(ids[part], ts) == [{"id": 1, "start": 3, "end": 4}, {"id": 2, "start": 8, "end": 9}]


def test_records():
    rec = to_records(attack_ids(MASK), MASK)
    assert rec[2] == {"id": 2, "timestamp": 2, "malicious": 1, "ids": True}
    assert rec[0] == {"id": 0, "timestamp": 0, "malicious": False, "ids": False}


def test_perfect_detector():
    m = evaluate_arrays(MASK, MASK)
    assert m["F1"] == 1 and m["Precision"] == 1 and m["Recall"] == 1
    assert m["Detected-Scenarios"] == [1, 2, 3] and m["Detected-Scenarios-Percent"] == 1
    assert m["FPA"] == 0 and m["TPA"] == 3 and m["Average-Time-to-Detection"] == 0
    assert m["eTaR"] == 1 and m["eTaP"] == 1
    assert m["Scenario-Recall"] == {1: 1.0, 2: 1.0, 3: 1.0}


def test_late_and_missed_detection():
    pred = np.zeros_like(MASK)
    pred[4] = True   # attack 1 detected 2 rows after its start
    pred[12] = True  # a false alarm
    m = evaluate_arrays(MASK, pred)
    assert m["Detected-Scenarios"] == [1]
    assert m["Average-Time-to-Detection"] == 2
    assert m["TPA"] == 1 and m["FPA"] == 1
    assert m["tp"] == 1 and m["fp"] == 1


def test_files_give_the_same_metrics_as_the_arrays(tmp_path):
    rng = np.random.default_rng(3)
    mask = np.zeros(400, dtype=bool)
    for s, e in [(50, 90), (150, 152), (300, 360)]:
        mask[s:e] = True
    pred = (mask & (rng.random(400) < 0.6)) | (rng.random(400) < 0.03)
    ids = attack_ids(mask)
    direct = evaluate_arrays(ids, pred)
    write_ipal(tmp_path / "d.ipal.gz", to_records(ids, pred))
    write_attacks(tmp_path / "a.json", attacks_from_ids(ids))
    main([str(tmp_path / "d.ipal.gz"), "--attacks", str(tmp_path / "a.json"), "--output", str(tmp_path / "m.json")])
    via_cli = json.load(open(tmp_path / "m.json"))
    for key, value in direct.items():
        if key == "_evaluation-config":
            continue
        if key == "Scenario-Recall":  # JSON turns the integer attack ids into strings
            value = {str(k): v for k, v in value.items()}
        if isinstance(value, float):
            assert abs(value - via_cli[key]) < 1e-12, key
        else:
            assert value == via_cli[key], key
