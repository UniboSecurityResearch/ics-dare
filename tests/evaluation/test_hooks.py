"""The IPAL metrics written by the adversarial, concealment and purification code: the
same numbers as evaluation.evaluate_part on the same decisions (no dataset, no model)."""
from types import SimpleNamespace

import numpy as np
import pytest

import splits
from evaluation import SUMMARY, evaluate_arrays, evaluate_part, summary

N = 3000
DATASET = "SYNTHETIC"  # no attack table: runs numbered 1, 2, ...; final part = the tail


def labels():
    y = np.zeros(N, dtype=bool)
    for s, e in [(200, 260), (700, 720), (1500, 1600), (2100, 2130), (2600, 2700)]:
        y[s:e] = True
    return y


def decisions(seed=0):
    rng = np.random.default_rng(seed)
    y = labels()
    return (y & (rng.random(N) < 0.4)) | (rng.random(N) < 0.005)


def test_evaluate_part_is_evaluate_arrays_on_the_part():
    y, flagged = labels(), decisions()
    ids = np.where(y, np.cumsum(y & ~np.r_[False, y[:-1]]), 0)
    b = splits.bounds(DATASET, N)
    m, records, attacks = evaluate_part(flagged, ids, DATASET, "final", first=10, last=N - 5)
    rows = np.arange(b.final_start, N - 5)
    ref = evaluate_arrays(ids[rows], flagged[rows], timestamps=rows)
    for k in SUMMARY:
        assert m[k] == ref[k], k
    assert records[0]["timestamp"] == b.final_start and records[-1]["timestamp"] == N - 6
    assert [a["id"] for a in attacks] == [3, 4, 5]  # the ids of the whole file
    with pytest.raises(ValueError):
        evaluate_part(flagged[:-1], ids, DATASET)
    assert summary(m, ["F1", "FPA"], "x_") == {"x_F1": m["F1"], "x_FPA": m["FPA"]}


def test_purification_calibration_metrics():
    pytest.importorskip("tensorflow")
    from adversarial.detector import repo_cached_detect
    from purification.calibration import ipal_final_metrics

    rng = np.random.default_rng(1)
    y = labels()
    scores_all = rng.random(N) * 0.5 + y * 0.6
    b = splits.bounds(DATASET, N)
    targets = np.arange(b.final_start + 7, N)  # a sequence model: the first rows are not scored
    ids = np.where(y, np.cumsum(y & ~np.r_[False, y[:-1]]), 0)
    m = ipal_final_metrics(scores_all[targets], targets, ids, DATASET, 0.55, 3, "CNN")
    flagged = np.zeros(N, dtype=bool)
    flagged[targets] = repo_cached_detect(scores_all[targets], 0.55, 3, "CNN", "same")
    ref, _, _ = evaluate_part(flagged, ids, DATASET, "final", targets[0], N)
    for k in SUMMARY:
        assert m[k] == ref[k], k


class FakeEvaluator:
    """DetectorEvaluator.detect_series on a series whose instance score is its first column."""

    first = 4

    def detect_series(self, x, theta, window):
        from adversarial.detector import repo_cached_detect
        inst = np.asarray(x[self.first:, 0], dtype=np.float64)
        return inst > theta, repo_cached_detect(inst, theta, window, "CNN", "same"), self.first


def test_concealment_metrics_before_and_after():
    pytest.importorskip("tensorflow")
    from concealment.base import AttackResult
    from concealment.metrics import IPAL_HEADLINE, IpalSetup, compute_metrics

    y = labels()
    x = np.zeros((N, 3))
    x[:, 0] = y * 1.0  # every attack row above theta: all detected before
    targets = np.flatnonzero(y)
    targets = targets[targets >= FakeEvaluator.first]
    concealed = x[targets].copy()
    concealed[:, 0] = 0.0  # concealment: every attack row back under theta
    result = AttackResult(x[targets], concealed, concealed - x[targets], np.ones(3, dtype=bool), {})
    ids = np.where(y, np.cumsum(y & ~np.r_[False, y[:-1]]), 0)
    ipal, out = IpalSetup(DATASET, ids), {}
    row = compute_metrics(config_name="c", attack="replay", constraint="unconstrained", result=result,
                          x_test=x, target_indices=targets, evaluator=FakeEvaluator(), theta=0.5, window=1,
                          ipal=ipal, ipal_out=out)
    assert row["recall_before"] == 1.0 and row["recall_after"] == 0.0 and row["attack_success_rate"] == 1.0
    assert row["ipal_before_Detected-Scenarios-Percent"] == 1.0
    assert row["ipal_after_Detected-Scenarios-Percent"] == 0.0
    assert set(f"ipal_after_{k}" for k in IPAL_HEADLINE) <= set(row)
    assert out["before"]["F1"] == 1.0 and out["part"] == "final"
    flagged = np.zeros(N, dtype=bool)
    flagged[FakeEvaluator.first:] = y[FakeEvaluator.first:]
    ref, _, _ = evaluate_part(flagged, ids, DATASET, "final", FakeEvaluator.first, N)
    assert out["before"]["eTaF1"] == ref["eTaF1"]


def test_adversarial_metrics_use_the_full_series():
    pytest.importorskip("tensorflow")
    from adversarial.evaluation import ipal_part_metrics

    y = labels()
    flagged = decisions(2)
    first = 9
    ctx = SimpleNamespace(x_test=np.zeros((N, 2)), labels=y, args=SimpleNamespace(dataset=DATASET))
    full = (first, flagged[first:], flagged[first:])
    m = ipal_part_metrics(ctx, full)
    ids = np.where(y, np.cumsum(y & ~np.r_[False, y[:-1]]), 0)
    f = flagged.copy()
    f[:first] = False
    ref, _, _ = evaluate_part(f, ids, DATASET, "final", first, N)
    for k in SUMMARY:
        assert m[k] == ref[k], k
    assert ipal_part_metrics(ctx, full) == m  # the attack ids are computed once
