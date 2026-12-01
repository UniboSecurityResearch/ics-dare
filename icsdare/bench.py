"""Run a benchmark from a JSON configuration: detectors x stages, one folder of results.

    python3 -m icsdare bench configs/bench_swat_example.json            # run, skipping finished tasks
    python3 -m icsdare bench CONFIG --plan                              # print the commands only
    python3 -m icsdare bench CONFIG --tasks tasks.txt                   # write a task file for the cluster
    sbatch --array=0-$(($(wc -l < tasks.txt) - 1)) --export=ALL,TASKS=$PWD/tasks.txt slurm/bench.sbatch
    python3 -m icsdare results OUT                                      # one table of everything

Configuration (every stage is optional; "args" are passed to the command as --key value,
true as a bare flag, a list as several values):

    {
      "out": "outputs/bench/swat",
      "dataset": "SWAT-CLEAN",
      "detectors": ["models/swatchrono_*_s7", "models/ipal_minmax"],
      "evaluate":    {"parts": ["final"]},
      "attribution": {"args": {"methods": ["MSE", "SM", "IG", "LEMNA"], "samples": 50}},
      "attacks":     [{"name": "pgd5", "attack": "pgd_mse", "goal": "evasion",
                       "args": {"epsilon-range-fraction": 0.05, "iterations": 100}}],
      "concealment": [{"name": "replay", "attack": "replay", "constraint": "unconstrained"}],
      "purification": [{"name": "diffpure50", "defense": "outputs/.../defense_tstar0050_k010_ddpm.json",
                        "args": {"concealed": ["..."], "whitebox": ["defended"], "full-final": true}}]
    }

Layout of the results (what ``icsdare results`` reads):
    OUT/evaluation/                      tools.evaluate_detectors (all detectors)
    OUT/attribution/<detector>/          main_attribution.py
    OUT/attacks/<detector>/<name>/       main_adversarial.py
    OUT/concealment/<detector>/<name>/   main_concealment.py
    OUT/purification/<name>/             main_purification.py evaluate
A task whose folder has a DONE file is skipped (re-running resumes). White-box attacks
are not run on IPAL baselines (not differentiable); they are listed as skipped.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
from typing import Dict, List, Tuple

Task = Tuple[str, List[str]]  # (output folder, command line after "python3")


def to_args(options: Dict) -> List[str]:
    out: List[str] = []
    for key, value in (options or {}).items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            out.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, (list, tuple)):
            out += [flag] + [str(v) for v in value]
        else:
            out += [flag, str(value)]
    return out


def detectors(patterns) -> List[str]:
    found: List[str] = []
    for p in patterns:
        matches = sorted(d.rstrip("/") for d in glob.glob(p) if os.path.isdir(d))
        if not matches:
            raise SystemExit(f"no detector folder matches {p}")
        found += [m for m in matches if m not in found]
    return found


def plan(cfg: Dict) -> Tuple[List[Task], List[str]]:
    """The tasks of a configuration, and the combinations left out (with the reason)."""
    from adversarial.attacks import ATTACKS
    from detector.store import read

    out, dataset = cfg["out"], cfg["dataset"]
    dets = detectors(cfg["detectors"])
    tasks: List[Task] = []
    skipped: List[str] = []
    if "evaluate" in cfg:
        ev = cfg["evaluate"] or {}
        tasks.append((os.path.join(out, "evaluation"),
                      ["-m", "tools.evaluate_detectors", "--dataset", dataset, "--out", os.path.join(out, "evaluation"),
                       "--parts", *ev.get("parts", ["final"])] + to_args(ev.get("args")) + dets))
    for det in dets:
        name = os.path.basename(det)
        baseline = read(det).is_baseline
        if "attribution" in cfg:
            folder = os.path.join(out, "attribution", name)
            tasks.append((folder, ["main_attribution.py", "--model-dir", det, "--dataset", dataset,
                                   "--out", folder] + to_args((cfg["attribution"] or {}).get("args"))))
        for a in cfg.get("attacks", []):
            label = a.get("name", f"{a['attack']}_{a.get('goal', 'evasion')}")
            cls = ATTACKS.get(a["attack"])
            if cls is None:
                raise SystemExit(f"unknown attack {a['attack']!r} ({', '.join(ATTACKS)})")
            if baseline and cls.requires_gradients:
                skipped.append(f"{name} / {label}: {a['attack']} needs gradients, {read(det).model_type} has none")
                continue
            folder = os.path.join(out, "attacks", name, label)
            tasks.append((folder, ["main_adversarial.py", "--dataset", dataset, "--model-dir", det,
                                   "--attack", a["attack"], "--goal", a.get("goal", "evasion"),
                                   "--output-dir", folder] + to_args(a.get("args"))))
        for c in cfg.get("concealment", []):
            label = c.get("name", f"{c['attack']}_{c.get('constraint', 'unconstrained')}")
            folder = os.path.join(out, "concealment", name, label)
            tasks.append((folder, ["main_concealment.py", "--dataset", dataset, "--model-dir", det,
                                   "--attack", c["attack"], "--constraint", c.get("constraint", "unconstrained"),
                                   "--output-dir", folder] + to_args(c.get("args"))))
    for p in cfg.get("purification", []):
        with open(p["defense"]) as fd:
            defense = json.load(fd)
        folder = os.path.join(out, "purification", p.get("name", os.path.basename(p["defense"])[:-5]))
        tasks.append((folder, ["main_purification.py", "evaluate", "--dataset", dataset,
                               "--model-dir", defense["model_dir"], "--defense", p["defense"],
                               "--out", folder] + to_args(p.get("args"))))
    return tasks, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--plan", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--tasks", default=None, help="write the tasks to this file (one per line) for slurm/bench.sbatch")
    ap.add_argument("--keep-going", action="store_true", help="run the next tasks after a failure")
    args = ap.parse_args(argv)
    with open(args.config) as fd:
        cfg = json.load(fd)
    for key in ("out", "dataset", "detectors"):
        if key not in cfg:
            raise SystemExit(f"{args.config}: missing {key!r}")
    tasks, skipped = plan(cfg)
    for s in skipped:
        print(f"skipped: {s}")
    if args.tasks:
        with open(args.tasks, "w") as fd:
            for folder, cmd in tasks:
                fd.write(" ".join(shlex.quote(x) for x in [folder] + cmd) + "\n")
        print(f"{len(tasks)} tasks written to {args.tasks}")
        return 0
    os.makedirs(cfg["out"], exist_ok=True)
    with open(os.path.join(cfg["out"], "bench.json"), "w") as fd:
        json.dump(cfg, fd, indent=1)
    failed = 0
    for k, (folder, cmd) in enumerate(tasks, 1):
        line = "python3 " + " ".join(shlex.quote(x) for x in cmd)
        if args.plan:
            print(line)
            continue
        if os.path.exists(os.path.join(folder, "DONE")):
            print(f"[{k}/{len(tasks)}] done already: {folder}")
            continue
        print(f"[{k}/{len(tasks)}] {line}", flush=True)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "log.txt"), "w") as log:
            status = subprocess.call([sys.executable, "-u"] + cmd, stdout=log, stderr=subprocess.STDOUT)
        if status == 0:
            open(os.path.join(folder, "DONE"), "w").close()
        else:
            failed += 1
            print(f"  FAILED (exit {status}), see {folder}/log.txt", flush=True)
            if not args.keep_going:
                return status
    if not args.plan:
        print(f"{len(tasks) - failed} of {len(tasks)} tasks done; table: python3 -m icsdare results {cfg['out']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
