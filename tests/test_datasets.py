"""The datasets added after SWaT and WADI: HAI 21.03, the TEP manipulations of Fung et al.,
BATADAL's attacks 8-14 (BATADAL-2, and BATADAL-2-WB concealed by Erba et al.'s white-box
attack). Loader on small synthetic files, attack tables, names (no dataset needed)."""
import csv
import io
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np
import pytest

import attack_table
import data_loader as D
import splits
from adversarial.targets import actuator_indices, infer_attack_labels

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------- names
def test_dataset_names():
    for name in ["SWAT-CLEAN", "HAI", "TEP", "TEP:line_m2s_a3", "BATADAL-2", "BATADAL-2-WB"]:
        assert D.is_dataset(name) and D.dataset_arg(name) == name
    for name in ["TEP:", "HAI-2", "swat"]:
        assert not D.is_dataset(name)
    assert D.base_dataset("TEP:cons_p5s_s9") == "TEP" and D.base_dataset("BATADAL-2-WB") == "BATADAL"
    assert D.base_dataset("HAI") == "HAI"
    assert splits.test_file("TEP:cons_p2s_s1") == "data/TEP/manipulations/TEP_test_cons_p2s_s1.csv"
    assert splits.test_rows("TEP:csum_p3s_s7") == 96001  # the known length without the file


# ---------------------------------------------------------------------- TEP
def test_tep_manipulation_names():
    a = attack_table.tep_attack("line_m2s_a3")
    assert (a.start, a.end) == (10000, 14000)  # hours 5 to 7 at 2000 rows per hour
    assert a.targets == ("A Feed (MV)",) and a.manipulations[0] == {"feature": "A Feed (MV)", "pattern": "line",
                                                                      "magnitude": -2}
    assert attack_table.tep_attack("cons_p5s_s40").targets == ("Comp G in Product",)
    assert attack_table.table("TEP") == [attack_table.tep_attack("cons_p2s_s1")]
    assert attack_table.has_table("TEP:csum_p3s_s7")
    for bad in ["cons_p2s", "cons_x2s_s1", "wave_p2s_s1", "cons_p2s_s99", "cons_p2s_b1"]:
        with pytest.raises(ValueError):
            attack_table.tep_attack(bad)


def test_tep_columns_and_actuators():
    assert len(D.TEP_COLUMNS) == 53 and len(set(D.TEP_COLUMNS)) == 53
    act = actuator_indices(D.TEP_COLUMNS)
    assert act == list(range(41, 53))  # the 12 manipulated variables


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fd:
        w = csv.writer(fd)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    return tmp_path


def test_tep_loader(workdir):
    rng = np.random.default_rng(0)
    raw_names = D.TEP_COLUMNS[:41] + [c.replace(" (MV)", "") for c in D.TEP_COLUMNS[41:]]  # repeated names
    write_csv(workdir / "data/TEP/TEP_train.csv", raw_names, rng.random((50, 53)).round(4))
    y = np.zeros(120)
    y[30:60] = 1
    write_csv(workdir / "data/TEP/manipulations/TEP_test_cons_p2s_s1.csv", raw_names + ["Atk"],
              np.c_[rng.random((120, 53)).round(4), y])
    x, cols = D.load_train_data("TEP")
    assert x.shape == (50, 53) and cols == D.TEP_COLUMNS
    assert (workdir / "models/TEP_scaler.pkl").exists()
    xt, yt, tc = D.load_test_data("TEP:cons_p2s_s1")
    assert xt.shape == (120, 53) and list(tc) == D.TEP_COLUMNS
    assert infer_attack_labels("TEP:cons_p2s_s1", yt).sum() == 30
    with pytest.raises(SystemExit, match="data/README.md"):
        D.load_test_data("TEP")  # TEP_test.csv not prepared
    write_csv(workdir / "data/TEP/TEP_test.csv", raw_names[:-1] + ["Atk"], rng.random((5, 53)))
    with pytest.raises(SystemExit, match="columns"):
        D.load_test_data("TEP")


# ---------------------------------------------------------------------- HAI
def test_hai_loader(workdir):
    header = ["time", "P1_B2004", "P1_FT01", "P2_SIT01", "attack", "attack_P1", "attack_P2", "attack_P3"]
    rows = [[f"2020-07-07 15:00:{k:02d}", k, 2 * k, 3 * k, int(10 <= k < 15), 0, 0, 0] for k in range(30)]
    write_csv(workdir / "data/HAI/HAI_train.csv", header, [r[:4] + [0, 0, 0, 0] for r in rows])
    write_csv(workdir / "data/HAI/HAI_test.csv", header, rows)
    x, cols = D.load_train_data("HAI")
    assert cols == ["P1_B2004", "P1_FT01", "P2_SIT01"]
    xt, yt, tc = D.load_test_data("HAI")
    assert xt.shape == (30, 3) and infer_attack_labels("HAI", yt).tolist() == [10 <= k < 15 for k in range(30)]


def test_hai_table():
    doc = json.load(open(ROOT / "data/HAI/attacks.json"))
    tab = attack_table.table("HAI")
    assert len(tab) == 50 and [a.id for a in tab] == list(range(1, 51))
    assert doc["files"][-1]["end"] == 402005 == splits.KNOWN_TEST_ROWS["HAI"]
    edges = {f["start"] for f in doc["files"]} | {f["end"] for f in doc["files"]}
    for a, b in zip(tab, tab[1:]):
        assert a.end < b.start
    for a in tab:
        assert a.length == a.ipal[0]["end"] - a.ipal[0]["start"] + 1  # IPAL ends are inclusive
        assert not any(a.start < e < a.end for e in edges)  # no attack across two files
        assert set(a.targets) <= set(a.attack_points) and a.manipulated == a.targets
        assert bool(a.note) == (len(a.targets) < len(a.attack_points))
    assert [a.id for a in tab if not a.targets] == [4, 5, 16, 25, 38]  # points not recorded


# ---------------------------------------------------------------------- BATADAL 8-14
def batadal_file(name):
    with tarfile.open(ROOT / "data/BATADAL.tar.gz") as t:
        rows = list(csv.reader(io.StringIO(t.extractfile(f"BATADAL/{name}").read().decode())))
    return rows[0], rows[1:]


@pytest.mark.parametrize("dataset,name", [("BATADAL-2", "test_dataset_2.csv"),
                                          ("BATADAL-2-WB", "test_whitebox_attack.csv")])
def test_batadal_2_table_is_the_labels(dataset, name):
    header, rows = batadal_file(name)
    mask = np.array([float(r[header.index("ATT_FLAG")]) > 0 for r in rows])
    assert attack_table.check(dataset, mask) == []
    tab = attack_table.table(dataset)
    assert [a.id for a in tab] == list(range(8, 15))
    assert all(set(a.targets) <= set(header) for a in tab)


def test_batadal_2_uses_the_batadal_training_file_and_scaler(workdir):
    with tarfile.open(ROOT / "data/BATADAL.tar.gz") as t:
        t.extractall(workdir / "data", filter="data") if hasattr(tarfile, "data_filter") else t.extractall(workdir / "data")
    x, cols = D.load_train_data("BATADAL-2")  # trains (fits the scaler) on BATADAL
    assert (workdir / "models/BATADAL_scaler.pkl").exists() and not (workdir / "models/BATADAL-2_scaler.pkl").exists()
    for ds in ("BATADAL-2", "BATADAL-2-WB"):
        xt, yt, tc = D.load_test_data(ds)
        assert list(tc) == list(cols) and xt.shape == (10081, len(cols))
    # the white-box file differs from test_dataset_2 only where Erba et al. concealed the attacks
    x2, y2, _ = D.load_test_data("BATADAL-2")
    xw, yw, _ = D.load_test_data("BATADAL-2-WB")
    changed = np.any(np.abs(x2 - xw) > 1e-6, axis=1)
    assert np.array_equal(y2, yw) and changed.any()
    assert changed[np.asarray(y2) == 0].mean() < 0.01
    with open(workdir / "models/BATADAL_scaler.pkl", "rb") as fd:
        assert pickle.load(fd).mean_.shape == (len(cols),)
