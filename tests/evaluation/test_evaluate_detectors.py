"""tools/evaluate_detectors.py on synthetic decisions (no dataset, no model needed)."""
import csv
import json
import sys

import numpy as np

import splits
import tools.evaluate_detectors as tool
from evaluation.cli import main as evaluate_cli

N = 2000


def fake_decisions(model_dir, dataset, batch_size=4096, gru_rule="same"):
    attack = np.zeros(N, dtype=bool)
    for s, e in [(100, 180), (400, 430), (900, 1000), (1500, 1530), (1800, 1900)]:
        attack[s:e] = True
    rng = np.random.default_rng(len(model_dir))
    flagged = (attack & (rng.random(N) < 0.5)) | (rng.random(N) < 0.01)
    return dict(name="AE-FAKE", model_type="AE", theta=0.1, window=1, flagged=flagged,
                attack=attack, first=50, last=N)


def test_tool_writes_ipal_files_that_reproduce_its_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "detector_decisions", fake_decisions)
    out = tmp_path / "eval"
    # a dataset without an attack table: the synthetic runs are numbered 1, 2, ...
    monkeypatch.setattr(sys, "argv", ["evaluate_detectors", "--parts", "tune", "final", "--dataset", "SYNTHETIC",
                                      "--out", str(out), "models/a", "models/bb"])
    tool.main()

    b = splits.bounds("SWAT-CLEAN", N)
    rows = list(csv.DictReader(open(out / "summary_final.csv")))
    assert [r["model"] for r in rows] == ["a", "bb"]
    assert int(rows[0]["rows"]) == b.final_end - b.final_start
    assert int(rows[0]["attacks"]) == 3  # the attacks starting at 900, 1500, 1800
    tune_attacks = json.load(open(out / "a" / "tune.attacks.json"))
    assert [a["id"] for a in tune_attacks] == [1, 2] and tune_attacks[0]["start"] == 100
    final_attacks = json.load(open(out / "a" / "final.attacks.json"))
    assert [a["id"] for a in final_attacks] == [3, 4, 5]  # ids are those of the whole file

    for part in ("tune", "final"):
        stored = json.load(open(out / "a" / f"{part}.metrics.json"))
        evaluate_cli([str(out / "a" / f"{part}.ipal.gz"), "--attacks", str(out / "a" / f"{part}.attacks.json"),
                      "--output", str(tmp_path / f"{part}.json")])
        again = json.load(open(tmp_path / f"{part}.json"))
        for key, value in stored.items():
            if key != "_evaluation-config":
                assert value == again[key], (part, key)
