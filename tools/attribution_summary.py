#!/usr/bin/env python3
"""Merge the ranks.csv files written by main_attribution.py and summarise them.

    python3 -m tools.attribution_summary outputs/attribution
    python3 -m tools.attribution_summary outputs/attribution --by pattern magnitude
    python3 -m tools.attribution_summary outputs/attribution --by feature_type --timing practical

Every ranks.csv under the given folders (outputs/attribution/<model>/<dataset>/<series>/)
is read with three columns taken from its path: model, dataset, series. Writes in the
first folder:

  all_ranks.csv      every row of every ranks.csv, with model, dataset, series
  summary_by_<keys>.csv  per (timing, method, keys...): attack-feature pairs, mean
                     rank_first / rank_mean / rank_best / rank_tavg, share ranked first
                     and in the top 5 (rank_first)

The default keys are model and dataset; useful others: series (clean vs attacked),
pattern, magnitude, feature_type (sensor / continuous / categorical actuator), multi, stage,
detected, model_type (the
architecture, from the model name). On the TEP manipulations (dataset TEP_<name>),
pattern and magnitude give Fung et al.'s tables by manipulation type and size.
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

from attribution.protocol import timing_arg

RANK_KEYS = ("rank_first", "rank_mean", "rank_best", "rank_tavg")


def read_ranks(roots):
    rows = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "ranks.csv"), recursive=True)):
            parts = os.path.relpath(os.path.dirname(path), root).split(os.sep)
            parts = ([""] * 3 + parts)[-3:]  # model / dataset / series
            with open(path, newline="") as fd:
                for r in csv.DictReader(fd):
                    r.update(model=parts[0], dataset=parts[1], series=parts[2],
                             model_type=parts[0].split("_")[1].upper() if "_" in parts[0] else parts[0])
                    rows.append(r)
    return rows


def summarise(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["timing"], r["method"]) + tuple(r.get(k, "") for k in keys)].append(r)
    out = []
    for g, sel in sorted(groups.items()):
        row = dict(timing=g[0], method=g[1], **{k: v for k, v in zip(keys, g[2:])}, pairs=len(sel))
        for k in RANK_KEYS:
            row[k] = sum(float(r[k]) for r in sel) / len(sel)
        row["top1"] = sum(float(r["rank_first"]) == 1 for r in sel) / len(sel)
        row["top5"] = sum(float(r["rank_first"]) <= 5 for r in sel) / len(sel)
        out.append(row)
    return out


def write(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--by", nargs="*", default=["model", "dataset"])
    ap.add_argument("--timing", type=timing_arg, default=None,
                    help="only this timing (early, best-guess, practical, practical+N)")
    ap.add_argument("--methods", nargs="*", default=None, help="only these methods")
    args = ap.parse_args(argv)
    rows = read_ranks(args.roots)
    if args.timing:
        rows = [r for r in rows if r["timing"] == args.timing]
    if args.methods:
        rows = [r for r in rows if r["method"] in args.methods]
    if not rows:
        raise SystemExit("no ranks.csv found")
    write(os.path.join(args.roots[0], "all_ranks.csv"), rows)
    summary = summarise(rows, args.by)
    name = "summary_by_" + ("_".join(args.by) or "method") + ".csv"
    write(os.path.join(args.roots[0], name), summary)
    width = max(len(" ".join(str(r.get(k, "")) for k in args.by)) for r in summary)
    for r in summary:
        label = " ".join(str(r.get(k, "")) for k in args.by)
        print(f"{r['timing']:>12} {r['method']:<14} {label:<{width}}  pairs {r['pairs']:>4}  rank first "
              f"{r['rank_first']:6.2f}  tavg {r['rank_tavg']:6.2f}  top1 {r['top1']:.2f}  top5 {r['top5']:.2f}")
    print(f"wrote {os.path.join(args.roots[0], 'all_ranks.csv')} and {name} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
