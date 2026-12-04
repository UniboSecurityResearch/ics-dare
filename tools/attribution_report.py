#!/usr/bin/env python3
"""Fung et al.'s tables, and the other metrics of attribution/EVALUATION.md, from the runs
of main_attribution.py.

    python3 -m tools.attribution_report outputs/attribution
    python3 -m tools.attribution_report outputs/attribution --by model_type dataset --rank tavg

Reads every ranks.csv under the given folders, with the config.json next to it (model,
model type, dataset, series), and the deletion.csv / randomization.csv of the runs made
with those checks. Rows are pooled over the runs by --by (default model_type: Fung et al.
pool SWaT, WADI and TEP per architecture). The AvgRank of a pair (attack, manipulated
feature) is its rank / number of features, at the first explained row (--rank first) or
of the time average (--rank tavg). Writes report.md and report_<table>.csv in --out
(default: the first folder):

  overall      per timing and method: pairs, AvgRank, share ranked first / top 5 / top 10
               (Fung et al. Table III and Fig. 5)
  delay        practical timings by detection delay: [0, 49], [50, 99], 100+ rows, and
               "late only" (50+) (Fig. 5)
  outcome      per timing: detected vs missed attacks (Fig. 5, best-guess)
  properties   at --properties-timing (default best-guess, Table V): Pearson correlation
               of log magnitude and AvgRank with its t-test; one-way ANOVA over the
               feature types (sensor / continuous / categorical actuator); one-way ANOVA
               single- vs multi-point; p below 0.05 / 3 (Bonferroni) marked *
  recall       Recall@1/3/5/10 per attack (Mishra et al. 2026), all attacks and the
               multi-point ones
  stage        share of pairs whose stage ranks first, mean stage rank / stages (ShaTS)
  deletion     mean deletion AUC and score left after deleting m features, with the
               oracle that deletes the manipulated ones (--deletion runs)
  randomization  mean Spearman correlation with the re-initialised detector
  cause        runs with the attack-free twin (TEP): where each method puts the root cause
               against the symptoms, the features the attack moved (ranks.csv columns
               of attribution.protocol.cause_symptoms)
  twin         runs with the twin: what the attack did (effect on the root and on the
               largest symptom, in standard deviations) and the anomaly score left when
               it is undone on the root, on the symptoms, on both, everywhere (twin.csv)

--by can also be pattern (TEP: cons, csum, line) or magnitude.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np

ALPHA = 0.05 / 3  # Bonferroni over the three tests of Table V
BUCKETS = ((0, 49), (50, 99), (100, None))


def _num(v, default=float("nan")):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def read_runs(roots: Sequence[str], name: str = "ranks.csv") -> List[Dict]:
    rows = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", name), recursive=True)):
            folder = os.path.dirname(path)
            cfg = {}
            if os.path.exists(os.path.join(folder, "config.json")):
                with open(os.path.join(folder, "config.json")) as fd:
                    cfg = json.load(fd)
            dataset = str(cfg.get("dataset", ""))
            meta = dict(run=os.path.relpath(folder, root), model=cfg.get("model", os.path.basename(folder)),
                        model_type=cfg.get("model_type", ""), dataset=dataset, series=cfg.get("series_name", ""))
            if dataset.startswith("TEP:"):  # pattern and magnitude of a TEP manipulation, for every file
                parts = dataset[4:].split("_")
                if len(parts) == 3:
                    meta.update(pattern=parts[0], magnitude_name=parts[1])
            if os.path.getsize(path) == 0:
                continue
            with open(path, newline="") as fd:
                for r in csv.DictReader(fd):
                    rows.append({**meta, **r})
    return rows


def avg_rank(r: Dict, rank: str) -> float:
    return _num(r[f"rank_{rank}"]) / _num(r["n_features"])


def group(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r.get(k, "") for k in keys)].append(r)
    return out


def overall(rows, by, rank):
    table = []
    for key, sel in sorted(group(rows, by + ["timing", "method"]).items()):
        ar = [avg_rank(r, rank) for r in sel]
        first = [_num(r["rank_first"]) for r in sel]
        table.append(dict(zip(by + ["timing", "method"], key), pairs=len(sel), avg_rank=float(np.mean(ar)),
                          top1=float(np.mean([f <= 1 for f in first])), top5=float(np.mean([f <= 5 for f in first])),
                          top10=float(np.mean([f <= 10 for f in first]))))
    return table


def by_delay(rows, by, rank):
    table = []
    practical = [r for r in rows if r["timing"].startswith("practical") and r.get("detection_delay", "") != ""]
    for key, sel in sorted(group(practical, by + ["timing", "method"]).items()):
        row = dict(zip(by + ["timing", "method"], key))
        for lo, hi in BUCKETS + ((50, None),):
            sub = [avg_rank(r, rank) for r in sel
                   if _num(r["detection_delay"]) >= lo and (hi is None or _num(r["detection_delay"]) <= hi)]
            label = "late_only" if (lo, hi) == (50, None) else f"delay_{lo}_{hi if hi is not None else 'plus'}"
            row[label] = float(np.mean(sub)) if sub else float("nan")
            row[f"{label}_pairs"] = len(sub)
        table.append(row)
    return table


def by_outcome(rows, by, rank):
    table = []
    for key, sel in sorted(group(rows, by + ["timing", "method"]).items()):
        row = dict(zip(by + ["timing", "method"], key))
        for outcome in ("True", "False"):
            sub = [avg_rank(r, rank) for r in sel if str(r.get("detected", "")) == outcome]
            label = "detected" if outcome == "True" else "missed"
            row[label] = float(np.mean(sub)) if sub else float("nan")
            row[f"{label}_pairs"] = len(sub)
        table.append(row)
    return table


def _magnitude(r) -> float:
    m = abs(_num(r.get("magnitude")))
    if not np.isfinite(m) or m <= 0:
        m = abs(_num(r.get("magnitude_data")))
    return m


def properties(rows, by, rank, timing):
    from scipy import stats
    table = []
    sel_rows = [r for r in rows if r["timing"] == timing]
    for key, sel in sorted(group(sel_rows, by + ["method"]).items()):
        row = dict(zip(by + ["method"], key), timing=timing, pairs=len(sel))
        ar = np.array([avg_rank(r, rank) for r in sel])
        mag = np.array([_magnitude(r) for r in sel])
        ok = np.isfinite(mag) & (mag > 0) & np.isfinite(ar)
        if ok.sum() >= 3 and np.ptp(np.log(mag[ok])) > 0 and np.ptp(ar[ok]) > 0:
            res = stats.pearsonr(np.log(mag[ok]), ar[ok])
            row.update(magnitude_r=float(res[0]), magnitude_p=float(res[1]), magnitude_n=int(ok.sum()))
        for name, labels, values in (
                ("type", ("sensor", "continuous actuator", "categorical actuator"), [r["feature_type"] for r in sel]),
                ("multi", ("False", "True"), [str(r["multi"]) for r in sel])):
            groups = [ar[[v == lab for v in values]] for lab in labels]
            for lab, g in zip(labels, groups):
                tag = {"False": "single", "True": "multi"}.get(lab, lab.replace(" ", "_"))
                row[f"{tag}_avg_rank"] = float(g.mean()) if len(g) else float("nan")
                row[f"{tag}_pairs"] = len(g)
            present = [g for g in groups if len(g) >= 2]
            if len(present) >= 2 and np.ptp(np.concatenate(present)) > 0:
                res = stats.f_oneway(*present)
                n = sum(len(g) for g in present)
                row.update({f"{name}_F": float(res[0]), f"{name}_df": f"{len(present) - 1},{n - len(present)}",
                            f"{name}_p": float(res[1])})
        table.append(row)
    return table


def recall(rows, by, ks=(1, 3, 5, 10)):
    table = []
    attacks = group(rows, by + ["run", "timing", "method", "attack"])
    per = defaultdict(list)
    for key, sel in attacks.items():
        first = [_num(r["rank_first"]) for r in sel]
        multi = len(sel) > 1
        per[key[:len(by)] + key[len(by) + 1:len(by) + 3]].append((multi, [np.mean([f <= k for f in first]) for k in ks]))
    for key, vals in sorted(per.items()):
        row = dict(zip(by + ["timing", "method"], key), attacks=len(vals))
        for subset, name in ((vals, "all"), ([v for v in vals if v[0]], "multi")):
            row[f"{name}_attacks"] = len(subset)
            for i, k in enumerate(ks):
                row[f"{name}_R@{k}"] = float(np.mean([v[1][i] for v in subset])) if subset else float("nan")
        table.append(row)
    return table


def stage(rows, by):
    table = []
    staged = [r for r in rows if r.get("stage_rank_first", "") not in ("", None)]
    for key, sel in sorted(group(staged, by + ["timing", "method"]).items()):
        table.append(dict(zip(by + ["timing", "method"], key), pairs=len(sel),
                          stage_top1=float(np.mean([_num(r["stage_rank_first"]) == 1 for r in sel])),
                          stage_avg_rank=float(np.mean([_num(r["stage_rank_first"]) / _num(r["n_stages"])
                                                        for r in sel]))))
    return table


def mean_table(rows, by, columns):
    table = []
    for key, sel in sorted(group(rows, by + ["timing", "method"]).items()):
        row = dict(zip(by + ["timing", "method"], key), attacks=len(sel))
        for c in columns:
            v = [_num(r.get(c)) for r in sel]
            v = [x for x in v if np.isfinite(x)]
            row[c] = float(np.mean(v)) if v else float("nan")
        table.append(row)
    return table


def cause(rows, by):
    """Root cause against symptoms, per timing and method (rows with the twin columns)."""
    rows = [r for r in rows if r.get("n_symptoms", "") != ""]
    table = []
    for key, sel in sorted(group(rows, by + ["timing", "method"]).items()):
        sym = [_num(r["symptom_best_rank"]) for r in sel if r.get("symptom_best_rank", "") != ""]
        table.append(dict(zip(by + ["timing", "method"], key), pairs=len(sel),
                          n_symptoms=float(np.mean([_num(r["n_symptoms"]) for r in sel])),
                          root_first_affected=float(np.mean([r["root_first_affected"] == "True" for r in sel])),
                          root_rank=float(np.mean([_num(r["rank_first"]) for r in sel])),
                          symptom_best_rank=float(np.mean(sym)) if sym else float("nan"),
                          top5_root=float(np.mean([_num(r["top5_root"]) for r in sel])),
                          top5_symptom=float(np.mean([_num(r["top5_symptom"]) for r in sel])),
                          top5_unaffected=float(np.mean([_num(r["top5_unaffected"]) for r in sel])),
                          effect_spearman=float(np.nanmean([_num(r["effect_spearman"]) for r in sel]))))
    return table


def twin(rows, by):
    """What the attack did and how much of the score each part of it carries, per timing."""
    table = []
    for key, sel in sorted(group(rows, by + ["timing"]).items()):
        row = dict(zip(by + ["timing"], key), attacks=len(sel))
        for c in ("n_symptoms", "effect_root", "effect_max_symptom"):
            row[c] = float(np.mean([_num(r[c]) for r in sel]))
        row["symptom_larger"] = float(np.mean([_num(r["effect_max_symptom"]) > _num(r["effect_root"]) for r in sel]))
        for c in ("score_root", "score_symptoms", "score_affected", "score_clean"):
            v = np.array([_num(r[c]) for r in sel])
            v = v[np.isfinite(v)]
            row[c] = float(np.median(v)) if len(v) else float("nan")
        row["root_undo_raises"] = float(np.mean([_num(r["score_root"]) > 1 for r in sel]))
        table.append(row)
    return table


def fmt(v):
    if isinstance(v, float):
        return "" if np.isnan(v) else f"{v:.3g}" if abs(v) < 1e-3 and v != 0 else f"{v:.3f}"
    return str(v)


def markdown(title, table, note=""):
    if not table:
        return ""
    keys = list(dict.fromkeys(k for r in table for k in r))
    lines = [f"## {title}", ""] + ([note, ""] if note else [])
    lines.append("| " + " | ".join(keys) + " |")
    lines.append("|" + "---|" * len(keys))
    for r in table:
        cells = []
        for k in keys:
            v = r.get(k, "")
            s = fmt(v)
            if k.endswith("_p") and isinstance(v, float) and v < ALPHA:
                s += " *"
            cells.append(s)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\n"


def write_csv(path, table):
    if not table:
        return
    keys = list(dict.fromkeys(k for r in table for k in r))
    with open(path, "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in table)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--by", nargs="*", default=["model_type"],
                    help="pool the runs by these columns (model_type, model, dataset, series)")
    ap.add_argument("--rank", choices=["first", "tavg", "mean", "best"], default="first")
    ap.add_argument("--properties-timing", default="best-guess")
    ap.add_argument("--methods", nargs="*", default=None, help="only these methods")
    ap.add_argument("--series", default="clean", help="only runs of this series ('' for all)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = read_runs(args.roots)
    if args.series:
        rows = [r for r in rows if r["series"] in (args.series, "")]
    if args.methods:
        rows = [r for r in rows if r["method"] in args.methods]
    if not rows:
        raise SystemExit("no ranks.csv found")
    by = list(args.by)
    tables = dict(overall=overall(rows, by, args.rank), delay=by_delay(rows, by, args.rank),
                  outcome=by_outcome(rows, by, args.rank),
                  properties=properties(rows, by, args.rank, args.properties_timing),
                  recall=recall(rows, by), stage=stage(rows, by))
    deletion = read_runs(args.roots, "deletion.csv")
    if deletion:
        tables["deletion"] = mean_table(deletion, by, ["deletion_auc", "deletion_at_m", "oracle_at_m"])
    randomization = read_runs(args.roots, "randomization.csv")
    if randomization:
        tables["randomization"] = mean_table(randomization, by, ["spearman"])
    if any(r.get("n_symptoms", "") != "" for r in rows):
        tables["cause"] = cause(rows, by)
    twin_rows = read_runs(args.roots, "twin.csv")
    if twin_rows:
        tables["twin"] = twin(twin_rows, by)
    out = args.out or args.roots[0]
    os.makedirs(out, exist_ok=True)
    notes = dict(
        overall=f"AvgRank = rank / features at the {args.rank} explained row (lower is better); top-k: share of "
                "pairs (attack, manipulated feature) ranked within k at the first row. Fung et al. Table III.",
        delay="Practical timings, AvgRank by the detection delay (rows from the attack start). Fung et al. Fig. 5.",
        outcome="AvgRank of the attacks the detector detects and misses. Fung et al. Fig. 5 (best-guess).",
        properties=f"At the {args.properties_timing} timing. Pearson r of log magnitude and AvgRank (t-test); "
                   "one-way ANOVA by feature type and by single/multi-point; * p < 0.05/3. Fung et al. Table V.",
        recall="Recall@k: share of an attack's manipulated features in the top k, averaged over attacks "
               "(Mishra et al. 2026).",
        stage="The stage of the manipulated feature: share ranked first, mean rank / stages (stage score: "
              "largest feature score). ShaTS.",
        deletion="Score left after deleting the top-k features (s_k / s_0): mean over k = 1..K (AUC, lower is "
                 "more faithful), at k = m manipulated features, and deleting exactly the manipulated ones "
                 "(oracle). Guo et al. 2018; Warnecke et al. 2020.",
        randomization="Spearman correlation of the attributions with those of the detector with re-initialised "
                      "weights (near 1: the attribution ignores what the detector learned). Adebayo et al. 2018.",
        cause="Against the attack-free twin, at the first explained row. Symptoms: non-manipulated features the "
              "attack moved by more than the threshold (std) in the explained context. root_first_affected: the "
              "root cause ranked above every symptom; top5_*: shares of the top 5; effect_spearman: rank "
              "correlation of the attribution with what the attack did to each feature.",
        twin="Per explained context: the attack's effect (max |x - twin| / std) on the root cause and on the "
             "largest symptom (symptom_larger: share where a symptom moved more than the root), and the median "
             "anomaly score left (share of the attacked score) when the twin's values replace the root, the "
             "symptoms, both, every feature; root_undo_raises: share where undoing the root alone raises it.")
    text = [f"# Attribution report\n\nRuns: {len({r['run'] for r in rows})}, pairs: "
            f"{len({(r['run'], r['timing'], r['attack'], r['feature']) for r in rows})}, pooled by "
            f"{', '.join(by) or 'nothing'}.\n\n"]
    for name, table in tables.items():
        write_csv(os.path.join(out, f"report_{name}.csv"), table)
        text.append(markdown(name, table, notes.get(name, "")))
    with open(os.path.join(out, "report.md"), "w") as fd:
        fd.write("".join(text))
    for r in tables["overall"]:
        label = " ".join(str(r[k]) for k in by)
        print(f"{label:<10} {r['timing']:>13} {r['method']:<14} pairs {r['pairs']:>4}  AvgRank {r['avg_rank']:.3f}  "
              f"top1 {r['top1']:.2f}  top5 {r['top5']:.2f}  top10 {r['top10']:.2f}")
    print(f"wrote {os.path.join(out, 'report.md')} and report_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
