"""ICS-DARE: one entry point for every stage of the benchmark. Run from the repository root:

    python3 -m icsdare <command> [options]        python3 -m icsdare <command> --help

  data       prepare an open dataset: data hai | data tep train|download|extract ...
             (SWaT and WADI are requested from iTrust: data/README.md)
  train      train a detector: a neural one (main_train.py: AE CNN DNN GRU LSTM LIN ID) or an
             IPAL baseline (main_train_baseline.py: MINMAX HISTOGRAM STEADYTIME AUTOREGRESSION GECO
             ISOLATIONFOREST), chosen by the model type
  evaluate   IPAL metrics of trained detectors on clean data (tools/evaluate_detectors.py)
  attribute  attribution of the alarms to the manipulated features (main_attribution.py)
  attribution-report     Fung et al.'s tables and tests over attribution runs (tools/attribution_report.py)
  attribution-synthetic  the synthetic attribution benchmark (tools/attribution_synthetic.py)
  attack     adversarial attacks, white and black box (main_adversarial.py)
  conceal    concealment attacks (main_concealment.py)
  purify     purification and attacks against it (main_purification.py <sub-command>)
  bench      a whole benchmark from a JSON configuration (icsdare/bench.py)
  results    one table of every result of a benchmark folder (icsdare/results.py)
  list       datasets, detectors in models/, attacks, attribution methods

Every command that needs a detector takes --model-dir models/<run>/ (detector/store.py).
"""
from __future__ import annotations

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPTS = {  # command -> (kind, target): a script of the repository root or a module
    "evaluate": ("module", "tools.evaluate_detectors"),
    "attribute": ("script", "main_attribution.py"),
    "attack": ("script", "main_adversarial.py"),
    "conceal": ("script", "main_concealment.py"),
    "purify": ("script", "main_purification.py"),
    "bench": ("module", "icsdare.bench"),
    "results": ("module", "icsdare.results"),
    "attribution-report": ("module", "tools.attribution_report"),
    "attribution-synthetic": ("module", "tools.attribution_synthetic"),
}


def run(kind: str, target: str, argv) -> int:
    """Run a script or module of the repository as if from the command line."""
    old = sys.argv
    sys.argv = [target] + list(argv)
    try:
        if kind == "module":
            runpy.run_module(target, run_name="__main__", alter_sys=True)
        else:
            runpy.run_path(os.path.join(ROOT, target), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        sys.argv = old
    return 0


def train(argv) -> int:
    from detector.store import BASELINE_MODELS
    model_type = next((a for a in argv if not a.startswith("-")), "")
    if model_type.upper() in BASELINE_MODELS:
        return run("script", "main_train_baseline.py", [model_type.upper()] + [a for a in argv if a != model_type])
    return run("script", "main_train.py", argv)


def data(argv) -> int:
    if not argv or argv[0] not in ("hai", "tep"):
        print("usage: python3 -m icsdare data hai [--raw DIR] | data tep {train,download,extract} ...\n"
              "SWaT and WADI are requested from iTrust and prepared with data/SWAT, data/WADI (data/README.md);\n"
              "BATADAL: cd data && tar -xvf BATADAL.tar.gz")
        return 2
    script = {"hai": "data/HAI/prepare_HAI.py", "tep": "data/TEP/prepare_TEP.py"}[argv[0]]
    return run("script", script, argv[1:])


def listing(argv) -> int:
    import glob
    import data_loader
    from attribution.explain import METHODS
    from adversarial.attacks import ATTACKS
    from detector.store import read
    print("datasets:", ", ".join(data_loader.TRAIN_DATASETS + data_loader.TEST_ONLY_DATASETS), "and TEP:<manipulation>")
    print("\ndetectors (models/*/):")
    for folder in sorted(glob.glob(os.path.join("models", "*", ""))):
        try:
            d = read(folder.rstrip("/"))
        except SystemExit:
            continue
        print(f"  {folder.rstrip('/'):<36} {d.model_type:<15} history {str(d.history):<5} theta {d.theta:.4g} "
              f"window {d.window}{'  (IPAL baseline)' if d.is_baseline else ''}")
    print("\nadversarial attacks (attack):")
    for name, cls in ATTACKS.items():
        print(f"  {name:<15} {cls.threat_model}")
    print("concealment attacks (conceal): replay, autoencoder (no access to the detector)")
    print("attribution methods (attribute):", ", ".join(METHODS))
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    command, rest = argv[0], argv[1:]
    if command == "train":
        return train(rest)
    if command == "data":
        return data(rest)
    if command == "list":
        return listing(rest)
    if command not in SCRIPTS:
        print(f"unknown command {command!r}\n{__doc__}")
        return 2
    return run(*SCRIPTS[command], rest)


if __name__ == "__main__":
    sys.exit(main())
