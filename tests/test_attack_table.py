"""attack_table.py and data/<DATASET>/attacks.json: the rows must be exactly the labels
written by data/<DATASET>/process_*.py (read from the scripts, so no dataset is needed)."""
import re
from pathlib import Path

import numpy as np
import pytest

import attack_table

ROOT = Path(__file__).resolve().parents[1]


def swat_label_runs():
    src = (ROOT / "data/SWAT/process_SWaT.py").read_text()
    return [(int(a), int(b)) for a, b in re.findall(r"real_ytest\[(\d+):(\d+)\] = 1", src)]


def wadi_label_runs():
    src = (ROOT / "data/WADI/process_WADI.py").read_text()
    body = src[src.index("attack_indices = ["):]
    body = body[:body.index("]") + 1]
    return [(int(a), int(b) + (int(c) if c else 0))
            for a, b, c in re.findall(r"\((\d+),\s*(\d+)\s*(?:\+\s*(\d+))?\)", body)]


def mask_from_runs(runs_, n):
    m = np.zeros(n, dtype=bool)
    for s, e in runs_:
        m[s:e] = True
    return m


@pytest.mark.parametrize("dataset,label_runs,n_rows,n_attacks", [
    ("SWAT", swat_label_runs, 449919, 32),
    ("WADI", wadi_label_runs, 172801, 14),
])
def test_rows_are_the_processed_labels(dataset, label_runs, n_rows, n_attacks):
    tab = attack_table.table(dataset)
    assert len(tab) == n_attacks
    assert [(a.start, a.end) for a in tab] == label_runs()
    mask = mask_from_runs(label_runs(), n_rows)
    assert attack_table.check(dataset, mask) == []
    ids = attack_table.row_ids(dataset, mask)
    assert set(np.unique(ids)) == {0} | {a.id for a in tab}
    for a in tab:
        assert np.all(ids[a.start:a.end] == a.id)


@pytest.mark.parametrize("dataset", ["SWAT", "WADI"])
def test_table_is_consistent(dataset):
    tab = attack_table.table(dataset)
    ids = [a.id for a in tab]
    assert len(set(ids)) == len(ids)
    assert ids == sorted(ids)  # documentation order is row order
    for a, b in zip(tab, tab[1:]):
        assert a.end < b.start  # separate runs, so row_ids is well defined
    for a in tab:
        assert a.id == a.doc[0]
        assert a.targets and a.manipulations and a.ipal and a.description
        # every target of Fung et al. is a documented manipulation or an IPAL attack point
        assert set(a.targets) <= set(a.manipulated) | set(a.attack_points)
        for m in a.manipulations:
            assert m["pattern"] in {"cons", "line"} and isinstance(m["magnitude"], (int, float))


def test_clean_variants_share_the_table():
    assert attack_table.table("SWAT-CLEAN") == attack_table.table("SWAT")
    assert attack_table.table("WADI-CLEAN") == attack_table.table("WADI")


def test_swat_rows_agree_with_ipal_times():
    """IPAL's SWaT timestamps are the documented times (UTC+1 epoch); the test file starts
    on 28/12/2015 10:00:00 with one row per second, 81 seconds are missing from it and the
    labels use corrected times (swat-corrections.md), so rows and IPAL times differ by
    tens of seconds, never by more than a few minutes."""
    t0 = 1451293200
    for a in attack_table.table("SWAT"):
        assert abs(a.start - (a.ipal[0]["start"] - t0)) <= 100, a.id


def test_merged_runs():
    swat = attack_table.by_id("SWAT")
    assert swat[10].doc == (10, 11) and [i["id"] for i in swat[10].ipal] == ["10", "11"]
    wadi = attack_table.by_id("WADI")
    assert wadi[3].doc == (3, 4) and wadi[3].ipal[0]["id"] == "3-4"
    assert "typo" in wadi[9].note


def test_mismatch_is_refused_or_renumbered(capsys):
    mask = mask_from_runs(swat_label_runs(), 449919)
    mask[1738] = False  # first attack one row shorter
    with pytest.raises(ValueError, match="does not match"):
        attack_table.row_ids("SWAT", mask)
    ids = attack_table.row_ids("SWAT", mask, strict=False)
    assert "WARNING" in capsys.readouterr().out
    assert ids[1739] == 1 and ids.max() == 32


def test_dataset_without_table():
    mask = np.array([0, 1, 1, 0, 0, 1, 0], dtype=bool)
    assert list(attack_table.row_ids("SYNTHETIC", mask)) == [0, 1, 1, 0, 0, 2, 0]
    assert attack_table.describe("SYNTHETIC", 1) is None
    with pytest.raises(ValueError):
        attack_table.table("SYNTHETIC")


def batadal_test_file():
    """data/BATADAL/test_dataset_1.csv read from the tarball of the repository."""
    import csv
    import io
    import tarfile
    with tarfile.open(ROOT / "data/BATADAL.tar.gz") as t:
        rows = list(csv.reader(io.StringIO(t.extractfile("BATADAL/test_dataset_1.csv").read().decode())))
    return rows[0], rows[1:]


def test_batadal_table_is_the_labels_of_the_bundled_file():
    header, rows = batadal_test_file()
    mask = np.array([float(r[header.index("ATT_FLAG")]) > 0 for r in rows])
    tab = attack_table.table("BATADAL")
    assert [a.id for a in tab] == list(range(1, 8))
    assert attack_table.check("BATADAL", mask) == []
    for a in tab:
        assert set(a.targets) <= set(header)  # in the column names of the file
        assert a.manipulated == a.targets
        # 4 rows per hour; IPAL's inclusive hourly interval has the same length within an hour
        ipal_hours = (a.ipal[0]["end"] - a.ipal[0]["start"]) / 3600 + 1
        assert abs(a.length / 4 - ipal_hours) <= 1, a.id


def test_concealment_eval_uses_the_table():
    pytest.importorskip("tensorflow")
    from purification import concealment_eval
    assert concealment_eval.SWAT_ATTACKS == [(a.id, a.start, a.end, "/".join(a.targets))
                                 for a in attack_table.table("SWAT")]
