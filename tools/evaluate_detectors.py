#!/usr/bin/env python3
"""IPAL-style evaluation of trained detectors, without attacker.

For every model folder, computes the detector's decision on every row of the test file
(exactly as tools/per_attack_detection.py and the attack code do), then, for each part of
the test file (tuning, final, see splits.py), writes in <out>/<model folder>/:

  <part>.ipal.gz        one IPAL message per row: id, timestamp (= row), malicious
                        (attack id or false), ids (the decision). No plant reading.
  <part>.attacks.json   the labelled attacks of that part, IPAL format (inclusive ends)
  <part>.metrics.json   every metric of ipal-evaluate (evaluation/README.md)

and <out>/summary_<part>.csv with the main metrics of all models (one row per model).
`python3 -m evaluation <part>.ipal.gz --attacks <part>.attacks.json` (or the original
ipal-evaluate) recomputes <part>.metrics.json from the two files.

Run from the repository root:
  python3 -m tools.evaluate_detectors models/swatchrono_*            # final part
  python3 -m tools.evaluate_detectors --parts tune final models/swatchrono_ae_s7
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

import splits
from evaluation import attack_ids, attacks_from_ids, evaluate_records, to_records
from evaluation.adapters import write_attacks, write_ipal, write_metrics
from tools.per_attack_detection import detector_decisions

# Columns of the summary tables: the scalar metrics most used in ICS papers.
SUMMARY = ["F1", "Precision", "Recall", "Fallout", "MCC",
           "Detected-Scenarios-Percent", "Average-Time-to-Detection", "Detection-Delay",
           "TPA", "FPA", "Penalty-Score",
           "eTaP", "eTaR", "eTaF1",
           "Affiliation-Precision", "Affiliation-Recall", "Affiliation-F1",
           "NAB-score-default", "BATADAL"]


def evaluate_part(decisions, ids, part, dataset):
    """Metrics of one part of the test file; also returns the IPAL messages and attacks."""
    n_rows = len(ids)
    start, end = splits.bounds(dataset, n_rows).part(part)
    start, end = max(start, decisions["first"]), min(end, decisions["last"])
    rows = np.arange(start, end)
    records = to_records(ids[start:end], decisions["flagged"][start:end], rows)
    attacks = attacks_from_ids(ids[start:end], rows)
    return evaluate_records(records, attacks), records, attacks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model_dirs", nargs="+")
    ap.add_argument("--dataset", default="SWAT-CLEAN")
    ap.add_argument("--parts", nargs="+", default=["final"], choices=["tune", "final", "all"])
    ap.add_argument("--out", default="outputs/evaluation")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--gru-window-rule", choices=["same", "legacy"], default="same",
                    help="GRU window rule; see main_adversarial.py --help")
    args = ap.parse_args()

    summary = {part: [] for part in args.parts}
    for model_dir in args.model_dirs:
        decisions = detector_decisions(model_dir, args.dataset, args.batch_size, args.gru_window_rule)
        if decisions is None:
            continue
        tag = os.path.basename(os.path.normpath(model_dir))
        out_dir = os.path.join(args.out, tag)
        os.makedirs(out_dir, exist_ok=True)
        ids = attack_ids(decisions["attack"])  # numbered on the whole file: stable across parts
        for part in args.parts:
            metrics, records, attacks = evaluate_part(decisions, ids, part, args.dataset)
            write_ipal(os.path.join(out_dir, f"{part}.ipal.gz"), records)
            write_attacks(os.path.join(out_dir, f"{part}.attacks.json"), attacks)
            write_metrics(os.path.join(out_dir, f"{part}.metrics.json"), metrics)
            row = {"model": tag, "rows": len(records), "attacks": len(attacks)}
            row.update({k: metrics.get(k) for k in SUMMARY})
            summary[part].append(row)
            print(f"{tag:<24} {part:<6} F1={_fmt(row['F1'])} scenarios={_fmt(row['Detected-Scenarios-Percent'])} "
                  f"TTD={_fmt(row['Average-Time-to-Detection'])} FPA={row['FPA']} eTaF1={_fmt(row['eTaF1'])} "
                  f"Aff-F1={_fmt(row['Affiliation-F1'])} NAB={_fmt(row['NAB-score-default'])}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    for part, rows in summary.items():
        if not rows:
            continue
        path = os.path.join(args.out, f"summary_{part}.csv")
        with open(path, "w", newline="") as fd:
            writer = csv.DictWriter(fd, fieldnames=["model", "rows", "attacks"] + SUMMARY)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _csv(v) for k, v in row.items()})
        print(f"wrote {path}")


def _fmt(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def _csv(x):
    return f"{x:.6g}" if isinstance(x, float) else x


if __name__ == "__main__":
    sys.exit(main())
