"""Every adversarial attack declares what it knows of the detector and what it optimises
(threat_model and optimization_objective in summary.csv); calibrate refuses a finished
output folder."""
import argparse

import pytest

pytest.importorskip("tensorflow")

from adversarial.attacks import ATTACKS  # noqa: E402

SCORE_BASED = {"pgd_mse", "fgsm_mse", "pgd_topk", "corrshift"}


def args():
    return argparse.Namespace(score="mean_mse", margin_beta=20.0, cw_confidence=0.0, cw_l2_weight=0.0,
                              kl_score_weight=1.0, hinge_margin=0.9)


def test_threat_models_and_objectives():
    for name, cls in ATTACKS.items():
        attack = cls()
        assert attack.threat_model in {"white-box", "black-box-scores", "black-box-decisions"}, name
        assert (attack.threat_model == "white-box") == cls.requires_gradients, name
        objective = attack.objective_name(args())
        assert (objective == "mean_mse") == (name in SCORE_BASED), (name, objective)
    assert ATTACKS["corrshift"]().threat_model == "black-box-scores"
    assert ATTACKS["corrshift_feva"]().threat_model == "black-box-decisions"


def test_calibrate_refuses_a_finished_folder(tmp_path):
    import main_purification
    (tmp_path / "summary.csv").write_text("done\n")
    a = main_purification.parse_args(["calibrate", "--model-dir", "m", "--out", str(tmp_path), "--t-star", "0"])
    with pytest.raises(SystemExit, match="calibration is done"):
        main_purification.calibrate(a)
