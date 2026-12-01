# Tools

Analysis and maintenance scripts. They are not imported by the rest of the code. Run them
from the repository root as modules (the relative paths `data/`, `models/`, `outputs/`
refer to the root):

```sh
python3 -m tools.<script> --help
```

| Script | What it does |
|---|---|
| `retune_thresholds.py` | re-chooses threshold and window of a trained detector; prints `reproduces stored: YES` when the stored `.json` is reproduced on this machine |
| `per_attack_detection.py` | detection of every labelled attack by a trained detector, no attacker |
| `evaluate_detectors.py` | IPAL-style evaluation of trained detectors on clean data: point, scenario and time-aware metrics (`evaluation/README.md`) |
| `attribution_summary.py` | merges the `ranks.csv` of `main_attribution.py` runs (models, datasets, TEP manipulations, attacked series) and summarises the ranks by any column (`--by model_type pattern magnitude`) |
| `model_search_summary.py` | table of the trained detectors of the hyperparameter search |
| `sweep_analysis.py` | tables of the evasion sweep (`slurm/swat_sweep.sbatch`) |
| `purification_report.py` | tables of the purification experiments |
| `purification_per_target.py` | per-target analysis and bootstrap intervals of a purification run |
| `purification_analysis/` | Perl analysis of the phase-2 purification records (usage in each header) |
