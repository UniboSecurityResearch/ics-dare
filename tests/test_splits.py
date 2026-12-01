"""splits.py cuts the test file exactly as main_train.py does
(utils.custom_train_test_split with shuffle=False)."""
import numpy as np
import pytest

import splits
import utils


@pytest.mark.parametrize("dataset", ["SWAT-CLEAN", "WADI", "BATADAL"])
@pytest.mark.parametrize("n", [10, 11, 100, 101, 997, 4177, 172801, 449919])
def test_bounds_match_custom_train_test_split(dataset, n):
    rows = np.arange(n)
    tune, final, _, _ = utils.custom_train_test_split(dataset, rows, rows, test_size=0.7, shuffle=False)
    b = splits.bounds(dataset, n)
    assert np.array_equal(tune, rows[b.tune_start:b.tune_end])
    assert np.array_equal(final, rows[b.final_start:b.final_end])
    assert sorted([*b.part("tune"), *b.part("final")])[0] == 0


def test_swat_final_start():
    assert splits.final_start("SWAT-CLEAN", 449919) == 134975


def test_final_start_refuses_head_final_part():
    with pytest.raises(ValueError):
        splits.final_start("BATADAL", 4177)


def test_test_rows_without_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no data/ here
    assert splits.test_rows("SWAT-CLEAN") == 449919
    with pytest.raises(FileNotFoundError):
        splits.test_rows("WADI")


def test_evaluation_part():
    assert splits.evaluation_part("SWAT-CLEAN") == "final" and splits.evaluation_part("HAI") == "final"
    assert splits.evaluation_part("BATADAL") == "final"
    for ds in ("TEP", "TEP:cons_p2s_s1", "BATADAL-2", "BATADAL-2-WB"):
        assert splits.evaluation_part(ds) == "all"
