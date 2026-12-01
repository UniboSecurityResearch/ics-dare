"""The attacks of the test files (the dataset's own attacks, not the adversarial ones of
adversarial/): rows, documentation numbers, attacked components.

One table per test file: ``data/<DATASET>/attacks.json`` for SWaT, WADI, BATADAL and
HAI (the -CLEAN variants use the same test file and the same table),
``data/BATADAL/attacks_2.json`` for BATADAL-2 and BATADAL-2-WB, and for the TEP
manipulations of Fung et al. a table built from the name of the manipulation
(``tep_attack``). Each attack is one labelled run of the test file:

  id             the attack number of the dataset documentation (the first one when two
                 documented attacks form one run, e.g. SWaT 10 and 11); the same id as
                 the attack files of IPAL (ipal_datasets), so results can be compared
  doc            every documented attack in the run
  start, end     rows of the test file, start inclusive, end exclusive: exactly the
                 labels written by data/<DATASET>/process_*.py
  description, attack_points
                 from ipal_datasets (MIT); attack_points are the components the
                 documentation says were manipulated
  targets        the attacked features used as ground truth by Fung et al. (NDSS 2024,
                 ics-anomaly-attribution, Apache-2.0), get_attack_indices
  manipulations  feature, pattern ('cons' constant, 'line' ramp) and magnitude (in
                 standard deviations) of each manipulated feature, from the same work
                 (get_attack_sds): the ground truth of attribution/. BATADAL and HAI:
                 IPAL's attack points that are columns of the data, no pattern or
                 magnitude; TEP: from the name of the manipulation
  note           a remark (merged documented attacks, HAI points not recorded, ...)
  time           HAI only: the time column of the first and last row of the attack
  ipal           IPAL's own interval(s) of the attack (its timestamps, inclusive)

The HAI table also has, at the top level, ``files``: the rows of each recording in the
concatenated test file (data/HAI/prepare_HAI.py).

``row_ids`` turns a table into one attack id per row and checks it against the labels,
so that an attack has the same number everywhere (evaluation, attribution, purification).
Datasets without a table number their labelled runs 1, 2, ...
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent

TABLES = {
    "SWAT": ROOT / "data" / "SWAT" / "attacks.json",
    "SWAT-CLEAN": ROOT / "data" / "SWAT" / "attacks.json",
    "WADI": ROOT / "data" / "WADI" / "attacks.json",
    "WADI-CLEAN": ROOT / "data" / "WADI" / "attacks.json",
    "BATADAL": ROOT / "data" / "BATADAL" / "attacks.json",
    "BATADAL-2": ROOT / "data" / "BATADAL" / "attacks_2.json",
    "BATADAL-2-WB": ROOT / "data" / "BATADAL" / "attacks_2.json",
    "HAI": ROOT / "data" / "HAI" / "attacks.json",
}

# TEP manipulations (Fung et al., NDSS 2024; data/TEP/README.md): the manipulated feature
# changes for two hours, rows 10000-14000 of the 96001 (2000 rows per hour, label set by
# the simulator's process_matlab_TEP.py). Name: <pattern>_<magnitude>_<location>, e.g.
# cons_p2s_s1: pattern cons / csum / line; magnitude p2s = +2, m2s = -2, p3s = +3,
# p5s = +5 standard deviations; location s<k> = measurement k, a<k> = manipulated
# variable k of the simulator. "TEP" alone is the manipulation cons_p2s_s1.
TEP_ATTACK_ROWS = (10000, 14000)
TEP_PATTERNS = ("cons", "csum", "line")


def tep_manipulation(dataset: str) -> str:
    """The TEP manipulation of a dataset name ("TEP" or "TEP:<manipulation>")."""
    if dataset == "TEP":
        from data_loader import TEP_DEFAULT_MANIPULATION
        return TEP_DEFAULT_MANIPULATION
    if dataset.startswith("TEP:"):
        return dataset[4:]
    raise ValueError(f"{dataset!r} is not a TEP dataset")


def tep_attack(manipulation: str) -> "Attack":
    """The attack of one TEP manipulation, from its name."""
    from data_loader import TEP_COLUMNS
    try:
        pattern, magnitude, location = manipulation.split("_")
        sign = {"p": 1, "m": -1}[magnitude[0]]
        if magnitude[-1] != "s":
            raise ValueError
        size = sign * int(magnitude[1:-1])
        number = int(location[1:])
        index = {"s": number - 1, "a": number + 40}[location[0]]  # Fung et al.'s attack_footer_to_sensor_idx
        feature = TEP_COLUMNS[index]
    except (ValueError, KeyError, IndexError):
        raise ValueError(f"not a TEP manipulation name: {manipulation!r} (e.g. cons_p2s_s1)") from None
    if pattern not in TEP_PATTERNS:
        raise ValueError(f"unknown TEP pattern {pattern!r} ({', '.join(TEP_PATTERNS)})")
    start, end = TEP_ATTACK_ROWS
    return Attack(id=1, doc=(1,), start=start, end=end,
                  description=f"{pattern} manipulation of {feature} ({location}), {size:+d} standard deviations, "
                              f"two hours",
                  attack_points=(feature,), targets=(feature,),
                  manipulations=({"feature": feature, "pattern": pattern, "magnitude": size},),
                  note=f"TEP manipulation {manipulation} (Fung et al., NDSS 2024)")


@dataclass(frozen=True)
class Attack:
    id: int
    doc: Tuple[int, ...]
    start: int
    end: int
    description: str = ""
    attack_points: Tuple[str, ...] = ()
    targets: Tuple[str, ...] = ()
    manipulations: Tuple[dict, ...] = ()
    ipal: Tuple[dict, ...] = ()
    note: str = ""

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def manipulated(self) -> Tuple[str, ...]:
        """Features with a documented manipulation (attribution ground truth), in order."""
        out: List[str] = []
        for m in self.manipulations:
            if m["feature"] not in out:
                out.append(m["feature"])
        return tuple(out)


def has_table(dataset: str) -> bool:
    return dataset in TABLES or dataset == "TEP" or dataset.startswith("TEP:")


def table(dataset: str) -> List[Attack]:
    """The attacks of ``dataset`` in row order. ValueError for a dataset without a table."""
    if dataset == "TEP" or dataset.startswith("TEP:"):
        return [tep_attack(tep_manipulation(dataset))]
    try:
        path = TABLES[dataset]
    except KeyError:
        raise ValueError(f"no attack table for {dataset!r} (tables: {sorted(TABLES)})") from None
    with open(path) as fd:
        raw = json.load(fd)["attacks"]
    out = [Attack(id=int(a["id"]), doc=tuple(a["doc"]), start=int(a["start"]), end=int(a["end"]),
                  description=a.get("description", ""), attack_points=tuple(a.get("attack_points", [])),
                  targets=tuple(a.get("targets", [])), manipulations=tuple(a.get("manipulations", [])),
                  ipal=tuple(a.get("ipal", [])), note=a.get("note", ""))
           for a in raw]
    return sorted(out, key=lambda a: a.start)


def by_id(dataset: str) -> Dict[int, Attack]:
    return {a.id: a for a in table(dataset)}


def runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """[start, end) of every run of True."""
    m = np.asarray(mask, dtype=bool).astype(np.int8)
    d = np.diff(np.r_[0, m, 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def check(dataset: str, attack_mask: np.ndarray) -> List[str]:
    """Differences between the table and the labels (empty list: they agree row by row)."""
    mask = np.asarray(attack_mask, dtype=bool)
    problems = []
    labelled = runs(mask)
    tab = [(a.start, a.end) for a in table(dataset)]
    if len(labelled) != len(tab):
        problems.append(f"{len(labelled)} labelled runs, {len(tab)} attacks in the table")
    for (ls, le), (ts, te) in zip(labelled, tab):
        if (ls, le) != (ts, te):
            problems.append(f"labelled run [{ls}, {le}) vs table [{ts}, {te})")
    if tab and tab[-1][1] > len(mask):
        problems.append(f"the table reaches row {tab[-1][1]}, the labels have {len(mask)} rows")
    return problems


def numbered(attack_mask: np.ndarray) -> np.ndarray:
    """Labelled runs numbered 1, 2, ... (0 on benign rows): the ids of a dataset without
    a table (same as evaluation.attack_ids)."""
    mask = np.asarray(attack_mask, dtype=bool)
    starts = mask & ~np.r_[False, mask[:-1]]
    return np.where(mask, np.cumsum(starts), 0).astype(np.int64)


def row_ids(dataset: str, attack_mask: np.ndarray, strict: bool = True) -> np.ndarray:
    """One attack id per row of the test file (0 on benign rows).

    With a table, the ids are the documented attack numbers, after checking that the
    table and the labels agree row by row: ValueError if they do not (strict), or the
    runs numbered 1, 2, ... with a warning (strict=False, e.g. a test file that is not
    the processed one). Without a table, the runs numbered 1, 2, ..."""
    mask = np.asarray(attack_mask, dtype=bool)
    if not has_table(dataset):
        return numbered(mask)
    problems = check(dataset, mask)
    if problems:
        msg = (f"the attack table of {dataset} does not match the labels: " + "; ".join(problems[:3])
               + (" ..." if len(problems) > 3 else ""))
        if strict:
            raise ValueError(msg)
        print(f"WARNING: {msg}. Attacks numbered 1, 2, ... instead.")
        return numbered(mask)
    ids = np.zeros(len(mask), dtype=np.int64)
    for a in table(dataset):
        ids[a.start:a.end] = a.id
    return ids


def describe(dataset: str, attack_id: int) -> Optional[Attack]:
    """The table entry of an attack id, or None (no table / unknown id)."""
    if not has_table(dataset):
        return None
    return by_id(dataset).get(int(attack_id))
