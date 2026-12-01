"""The port gives the same output as ipal-evaluate: its own reference output for
tests/evaluation/data/testfile-2.ipal.gz (files from ipal_evaluate's misc/tests and
tests/snapshots, MIT). Compared as ipal_evaluate's tests do: same number of lines, lines
marked ###IGNORE-LINE### skipped, every value equal (floats within 1e-12)."""
import json
import math
from pathlib import Path

from evaluation.cli import main

DATA = Path(__file__).parent / "data"


def _compare(expected, actual, path=""):
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key == "_evaluation-config":  # file names differ; settings checked below
                continue
            assert key in actual, f"missing {path}{key}"
            _compare(value, actual[key], f"{path}{key}.")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), path
        for i, (e, a) in enumerate(zip(expected, actual)):
            _compare(e, a, f"{path}{i}.")
    elif isinstance(expected, float) and isinstance(actual, (float, int)):
        assert (math.isnan(expected) and math.isnan(actual)) or abs(expected - actual) <= 1e-12, path
    else:
        assert expected == actual, f"{path}: {expected!r} != {actual!r}"


def test_same_output_as_ipal_evaluate(tmp_path):
    out = tmp_path / "out.json"
    main(["--attacks", str(DATA / "attacks-2.json"), "--timed-dataset", "true",
          str(DATA / "testfile-2.ipal.gz"), "--output", str(out)])
    val_lines = (DATA / "testfile-2.expected.json").read_text().splitlines(True)
    out_lines = out.read_text().splitlines(True)
    assert len(val_lines) == len(out_lines)
    pairs = [(v, o) for v, o in zip(val_lines, out_lines) if "###IGNORE-LINE###" not in v]
    expected = json.loads("".join(v for v, _ in pairs))
    actual = json.loads("".join(o for _, o in pairs))
    _compare(expected, actual)
    for key in ("fscore_beta", "eTaPR_theta_p", "eTaPR_theta_r", "eTaPR_delta",
                "batadal_gamma", "nab_profiles", "alarm_gracetime"):
        assert expected["_evaluation-config"][key] == actual["_evaluation-config"][key], key
