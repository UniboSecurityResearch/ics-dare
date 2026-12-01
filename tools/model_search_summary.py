#!/usr/bin/env python3
"""Table of the trained SWAT-CLEAN detectors (read-only; standard library only, so it
runs on the login node).

    python3 -m tools.model_search_summary                  # search_* and swatchrono_* runs
    python3 -m tools.model_search_summary --out outputs/model_search

Reads the training record models/<run>/<model>.json written by main_train.py for every
run folder models/search_<tag>_s<seed> (slurm/swat_model_search.sbatch) and
models/swatchrono_<arch>_s<seed> (the reference detectors), and writes

  runs.csv     one row per run: architecture, configuration, seed, chosen percentile and
               window, F1 and FPR on the TUNING part of the test file (the selection
               value), F1 / precision / recall / FPR on the FINAL part;
  configs.csv  one row per configuration: number of seeds, mean and sample standard
               deviation of the tuning F1 and of the final metrics over the seeds.

and prints, per architecture, the configurations ordered by mean tuning F1.

A configuration is CHOSEN on the tuning F1 (validation_selection_value), never on the
final metrics: the final part of the test file is only reported.
"""

import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys

RUN = re.compile(r"^(search|swatchrono)_.*_s(\d+)$")
FINAL = ("final_f1", "final_precision", "final_recall", "final_fpr")


def load(models_dir):
    rows = []
    for folder in sorted(glob.glob(os.path.join(models_dir, "*"))):
        run = os.path.basename(folder)
        m = RUN.match(run)
        if not m or not os.path.isdir(folder):
            continue
        records = sorted(glob.glob(os.path.join(folder, "*.json")))
        if len(records) != 1:
            print(f"skipped {run}: expected one model .json, found {len(records)}", file=sys.stderr)
            continue
        with open(records[0]) as fd:
            p = json.load(fd)
        name = os.path.basename(records[0])[:-5]            # e.g. CNN-SWAT-CLEAN-l3-hist100-kern3-units128
        arch = name.split("-")[0]
        config = name[len(arch) + 1:].replace("SWAT-CLEAN", "").strip("-") or "-"
        if p.get("final_f1") is None:
            print(f"skipped {run}: no final_f1 in the record (training not finished?)", file=sys.stderr)
            continue
        rows.append(dict(
            run=run, kind=m.group(1), arch=arch, config=config, seed=int(m.group(2)),
            percentile=p.get("threshold_percentile"), window=p.get("best_window"), theta=p.get("best_theta"),
            tune_f1=p.get("validation_selection_value"), tune_fpr=p.get("validation_fpr"),
            **{k: p.get(k) for k in FINAL}))
    return rows


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return "", ""
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else "")


def by_config(rows):
    out = []
    for arch, config in sorted({(r["arch"], r["config"]) for r in rows}):
        group = [r for r in rows if (r["arch"], r["config"]) == (arch, config)]
        # the same seed trained twice (reference + search): one value per seed, the search run
        seeds = {}
        for r in sorted(group, key=lambda r: r["kind"] == "search"):
            seeds[r["seed"]] = r
        group = list(seeds.values())
        row = dict(arch=arch, config=config, seeds=" ".join(str(s) for s in sorted(seeds)), n_seeds=len(group),
                   reference=int(any(r["kind"] == "swatchrono" for r in rows
                                     if (r["arch"], r["config"]) == (arch, config))))
        for key in ("tune_f1",) + FINAL:
            row[key + "_mean"], row[key + "_std"] = mean_std([r[key] for r in group])
        out.append(row)
    return out


def write(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else (str(v) if v != "" else "  -   ")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="outputs/model_search")
    args = ap.parse_args()
    rows = load(args.models)
    if not rows:
        print(f"no search_* or swatchrono_* run with a training record in {args.models}/")
        return 1
    configs = by_config(rows)
    os.makedirs(args.out, exist_ok=True)
    write(rows, os.path.join(args.out, "runs.csv"))
    write(configs, os.path.join(args.out, "configs.csv"))
    for arch in sorted({c["arch"] for c in configs}):
        print(f"== {arch}: configurations by mean tuning F1 (chosen on this column; * = reference detectors)")
        print(f"   {'configuration':<34} seeds  tune F1  +-std    final F1 +-std    recall   FPR")
        group = [c for c in configs if c["arch"] == arch]
        for c in sorted(group, key=lambda c: -(c["tune_f1_mean"] or 0)):
            print(f" {'*' if c['reference'] else ' '} {c['config']:<34} {c['n_seeds']:>3}    "
                  f"{fmt(c['tune_f1_mean'])}  {fmt(c['tune_f1_std'])}  {fmt(c['final_f1_mean'])}  "
                  f"{fmt(c['final_f1_std'])}  {fmt(c['final_recall_mean'])}  {fmt(c['final_fpr_mean'])}")
    print(f"written: {args.out}/runs.csv ({len(rows)} runs), {args.out}/configs.csv ({len(configs)} configurations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
