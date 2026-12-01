# Tests

From the repository root, with the packages of `requirements.txt` and `pytest`:

```sh
python3 -m pytest                       # tests/: splits, attacks, decision rule, evaluation, attribution (a few seconds)
python3 -m purification.tests.test_schedule     # purification: six scripts, see purification/README.md
```

None of them needs a dataset or a trained model.

| File | What it checks |
|---|---|
| `test_splits.py` | `splits.py` cuts the test file exactly as `main_train.py` |
| `test_decision_rule.py` | the single decision rule equals the per-model copies it replaced |
| `baselines/` | the IPAL baselines: alarms identical to IPAL's original classes on synthetic plants (stored outputs of IPAL in `data/`), causality and bounded history, save/load through `detector/store.py`, `main_train_baseline.py` end to end |
| `test_icsdare.py` | `python3 -m icsdare`: the benchmark plan (every generated command is accepted by its script), the task file, the results table, the dispatch of the commands |
| `test_threat_models.py` | every attack declares its threat model and objective; `calibrate` keeps a finished folder |
| `test_datasets.py` | HAI, TEP and BATADAL-2 / BATADAL-2-WB: dataset names, the loader on small synthetic files, the TEP manipulation names, the HAI table, the BATADAL 8-14 table against the bundled files |
| `test_attack_table.py` | `data/*/attacks.json` equals the labels written by `data/*/process_*.py`, agrees with IPAL's attack times, and is the table `purification/concealment_eval.py` uses |
| `evaluation/` | the port of ipal_evaluate (its own tests and reference output), the array-to-IPAL conversion, `tools/evaluate_detectors.py`, and the IPAL metrics written by the adversarial, concealment and purification code (`test_hooks.py`) |
| `attribution/test_summary.py` | `tools/attribution_summary.py` on `ranks.csv` files laid out as `main_attribution.py` writes them |
| `attribution/` | the attribution methods on toy detectors (gradients, completeness of IG and EG, every method finds the manipulated feature, the L1 fit, ranks) and `main_attribution.py` end to end |
