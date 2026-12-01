"""icsdare: the single entry point, the benchmark runner and the results table (no data)."""
import csv
import json
import sys

import pytest

pytest.importorskip("tensorflow")

from icsdare import bench, results  # noqa: E402
from icsdare.__main__ import main as icsdare_main  # noqa: E402

CONFIG = {
    "out": "OUT",
    "dataset": "SWAT-CLEAN",
    "detectors": ["models/swatchrono_ae_s7", "models/swatchrono_cnn_s7"],
    "evaluate": {"parts": ["final"]},
    "attribution": {"args": {"methods": ["MSE", "SM"], "samples": 5, "lemna-rows": 2}},
    "attacks": [{"name": "pgd", "attack": "pgd_mse", "goal": "evasion",
                 "args": {"epsilon-range-fraction": 0.05, "protect-actuators": True}},
                {"name": "feva", "attack": "corrshift_feva", "goal": "evasion",
                 "args": {"epsilon-range-fraction": 0.05}}],
    "concealment": [{"name": "replay", "attack": "replay", "constraint": "unconstrained"}],
}


def test_plan_and_every_command_parses(monkeypatch):
    tasks, skipped = bench.plan(CONFIG)
    assert skipped == []
    assert len(tasks) == 1 + 2 * (1 + 2 + 1)  # evaluate + per detector: attribution, 2 attacks, 1 concealment
    import main_attribution
    from adversarial.cli import parse_args as adversarial_args
    from concealment.cli import parse_args as concealment_args
    for folder, cmd in tasks:
        if cmd[0] == "main_attribution.py":
            a = main_attribution.parse_args(cmd[1:])
            assert a.model_dir.startswith("models/") and a.out == folder
        elif cmd[0] == "main_adversarial.py":
            monkeypatch.setattr(sys, "argv", cmd)
            a = adversarial_args()
            assert a.output_dir == folder and a.instance_threshold is not None and a.detection_window > 1
            assert a.protect_actuators == (a.attack == "pgd_mse")
        elif cmd[0] == "main_concealment.py":
            a = concealment_args(cmd[1:])
            assert a.output_dir == folder and a.model_type in ("AE", "CNN")
        else:
            assert cmd[:2] == ["-m", "tools.evaluate_detectors"] and cmd[-2:] == CONFIG["detectors"]


def test_task_file_and_plan_mode(tmp_path, capsys):
    cfg = dict(CONFIG, out=str(tmp_path / "out"))
    path = tmp_path / "bench.json"
    path.write_text(json.dumps(cfg))
    assert bench.main([str(path), "--tasks", str(tmp_path / "tasks.txt")]) == 0
    lines = (tmp_path / "tasks.txt").read_text().splitlines()
    assert len(lines) == 9 and lines[0].startswith(str(tmp_path / "out" / "evaluation"))
    assert bench.main([str(path), "--plan"]) == 0
    assert "python3 main_adversarial.py" in capsys.readouterr().out


def test_results_table(tmp_path):
    out = tmp_path / "out"

    def write(rel, rows):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as fd:
            w = csv.DictWriter(fd, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write("evaluation/summary_final.csv", [{"model": "m1", "rows": 10, "attacks": 2, "F1": 0.8, "FPA": 3}])
    write("attacks/m1/pgd/summary.csv", [{"attack": "pgd_mse", "goal": "evasion", "threat_model": "white-box",
                                         "attack_success_rate": 0.5, "ipal_before_F1": 0.8, "ipal_after_F1": 0.4}])
    write("concealment/m1/replay/comparison.csv", [{"config": "replay_unconstrained", "attack": "replay",
                                                    "constraint": "unconstrained", "attack_success_rate": 0.9,
                                                    "ipal_after_F1": 0.1}])
    write("attribution/m1/summary.csv", [{"timing": "real", "method": "SM", "pairs": 4, "rank_first": 2.5,
                                          "rank_tavg": 2, "top1": 0.5, "top5": 1}])
    (out / "purification/d1").mkdir(parents=True)
    (out / "purification/d1/summary.json").write_text(json.dumps(
        {"model": "m1", "defense": {"purifier_kind": "diffpure"},
         "attacks": {"none": {"flagged": 0.9, "attacks_detected": 1.0, "ipal_F1": 0.7, "settings": {"attack": "none"}}}}))
    assert results.main([str(out)]) == 0
    rows = list(csv.DictReader(open(out / "results.csv")))
    assert [r["stage"] for r in rows] == ["evaluate", "attack", "conceal", "attribute", "purify"]
    assert rows[1]["threat_model"] == "white-box" and rows[1]["ipal_after_F1"] == "0.4"
    assert rows[3]["item"] == "SM" and rows[3]["top1"] == "0.5"
    assert rows[4]["ipal_F1"] == "0.7" and rows[4]["defense"] == "diffpure"


def test_entry_point(monkeypatch, capsys):
    assert icsdare_main(["--help"]) == 0 and "bench" in capsys.readouterr().out
    assert icsdare_main(["nonsense"]) == 2
    calls = []
    monkeypatch.setattr("icsdare.__main__.run", lambda kind, target, argv: calls.append((target, list(argv))) or 0)
    icsdare_main(["train", "minmax", "SWAT-CLEAN", "--run_name", "x"])
    icsdare_main(["train", "CNN", "SWAT-CLEAN", "--run-name", "y"])
    icsdare_main(["attack", "--help"])
    assert calls[0] == ("main_train_baseline.py", ["MINMAX", "SWAT-CLEAN", "--run_name", "x"])
    assert calls[1] == ("main_train.py", ["CNN", "SWAT-CLEAN", "--run-name", "y"])
    assert calls[2] == ("main_adversarial.py", ["--help"])
    assert icsdare_main(["list"]) == 0 and "swatchrono_cnn_s7" in capsys.readouterr().out


def test_plan_leaves_white_box_attacks_out_for_baselines(tmp_path, monkeypatch):
    import numpy as np
    from baselines import BASELINES
    folder = tmp_path / "models" / "ipal_minmax"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    model = BASELINES["MINMAX"]().fit(rng.standard_normal((200, 3)), ["a", "b", "c"])
    model.save(str(folder / "MINMAX-SWAT-CLEAN"),
               extra={"model_type": "MINMAX", "history": 0, "best_theta": 1.0, "best_window": 1, "instance_score": "max"})
    cfg = dict(CONFIG, detectors=[str(folder), "models/swatchrono_ae_s7"])
    tasks, skipped = bench.plan(cfg)
    attacks = [(cmd[cmd.index("--model-dir") + 1], cmd[cmd.index("--attack") + 1])
               for _, cmd in tasks if cmd[0] == "main_adversarial.py"]
    assert (str(folder), "pgd_mse") not in attacks and (str(folder), "corrshift_feva") in attacks
    assert ("models/swatchrono_ae_s7", "pgd_mse") in attacks
    assert len(skipped) == 1 and "needs gradients" in skipped[0]
    from adversarial.cli import parse_args
    monkeypatch.setattr(sys, "argv", ["x", "--dataset", "SWAT-CLEAN", "--model-dir", str(folder), "--attack", "corrshift",
                                      "--goal", "evasion"])
    a = parse_args()
    assert a.model_type == "MINMAX" and a.instance_score == "max_mse" and a.score == "max_mse"
    assert a.instance_threshold == 1.0 and a.model_path.endswith("MINMAX-SWAT-CLEAN.json")
