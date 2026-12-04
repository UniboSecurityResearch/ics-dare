"""One table of every result of a benchmark folder written by ``python3 -m icsdare bench``.

    python3 -m icsdare results outputs/bench/swat           # writes OUT/results.csv and prints a summary

One row per (stage, detector, item): the clean evaluation of each detector, each
adversarial attack and goal, each concealment configuration, each attribution method
and timing, each attacked series of a purification evaluation. Common columns: stage,
detector, item, setting (goal, constraint or timing), threat_model; then the metrics of
the stage, with the same names everywhere for the IPAL ones (clean: F1, ...; under
attack: ipal_before_<metric>, ipal_after_<metric>).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from typing import Dict, List

HEAD = ["stage", "detector", "item", "setting", "threat_model"]
IPAL = ["F1", "Detected-Scenarios-Percent", "Average-Time-to-Detection", "FPA", "eTaF1", "Affiliation-F1"]


def _rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as fd:
        return list(csv.DictReader(fd))


def _ipal_pairs(r: Dict) -> Dict:
    return {k: r[k] for k in r if k.startswith(("ipal_before_", "ipal_after_"))}


def collect(out: str) -> List[Dict]:
    table: List[Dict] = []
    for path in sorted(glob.glob(os.path.join(out, "evaluation", "summary_*.csv"))):
        part = os.path.basename(path)[len("summary_"):-4]
        for r in _rows(path):
            table.append(dict(stage="evaluate", detector=r["model"], item="clean", setting=part,
                              threat_model="", **{k: r.get(k, "") for k in IPAL}))
    for path in sorted(glob.glob(os.path.join(out, "attacks", "*", "*", "summary.csv"))):
        det = path.split(os.sep)[-3]
        for r in _rows(path):
            table.append(dict(stage="attack", detector=det, item=r.get("attack", ""), setting=r.get("goal", ""),
                              threat_model=r.get("threat_model", ""), ASR=r.get("attack_success_rate", ""),
                              objective=r.get("optimization_objective", ""), linf=r.get("linf_scaled", ""),
                              **_ipal_pairs(r)))
    for path in sorted(glob.glob(os.path.join(out, "concealment", "*", "*", "comparison.csv"))):
        det = path.split(os.sep)[-3]
        for r in _rows(path):
            table.append(dict(stage="conceal", detector=det, item=f"{r.get('attack', '')}:{r.get('config', '')}",
                              setting=r.get("constraint", ""), threat_model="no access",
                              ASR=r.get("attack_success_rate", ""), **_ipal_pairs(r)))
    for path in sorted(glob.glob(os.path.join(out, "attribution", "*", "summary.csv"))):
        det = path.split(os.sep)[-2]
        for r in _rows(path):
            table.append(dict(stage="attribute", detector=det, item=r.get("method", ""), setting=r.get("timing", ""),
                              threat_model="", pairs=r.get("pairs", ""), avg_rank=r.get("avg_rank", ""),
                              rank_first=r.get("rank_first", ""), rank_tavg=r.get("rank_tavg", ""),
                              top1=r.get("top1", ""), top5=r.get("top5", ""), top10=r.get("top10", "")))
    for path in sorted(glob.glob(os.path.join(out, "purification", "*", "summary.json"))):
        with open(path) as fd:
            s = json.load(fd)
        defense = s.get("defense", {})
        label = f"{os.path.basename(os.path.dirname(path))}"
        for attack, r in s.get("attacks", {}).items():
            table.append(dict(stage="purify", detector=s.get("model", ""), item=attack, setting=label,
                              threat_model=(r.get("settings", {}) or {}).get("attack", ""),
                              defense=defense.get("purifier_kind", ""), flagged=r.get("flagged", ""),
                              attacks_detected=r.get("attacks_detected", ""),
                              **{f"ipal_{k}": r.get(f"ipal_{k}", "") for k in IPAL}))
    return table


def write(path: str, table: List[Dict]) -> None:
    keys = list(HEAD)
    for r in table:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=keys)
        w.writeheader()
        w.writerows(table)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", help="a benchmark folder (the 'out' of the configuration)")
    args = ap.parse_args(argv)
    table = collect(args.out)
    if not table:
        raise SystemExit(f"{args.out}: no result found (layout: icsdare/bench.py)")
    path = os.path.join(args.out, "results.csv")
    write(path, table)
    counts: Dict[str, int] = {}
    for r in table:
        counts[r["stage"]] = counts.get(r["stage"], 0) + 1
    print(f"wrote {path}: " + ", ".join(f"{n} {s}" for s, n in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
