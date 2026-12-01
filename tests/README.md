# Tests

From the repository root, with the packages of `requirements.txt` and `pytest`:

```sh
python3 -m pytest                       # tests/: splits, decision rule, evaluation (seconds)
python3 -m purification.tests.test_schedule     # purification: six scripts, see purification/README.md
```

None of them needs a dataset or a trained model.

| File | What it checks |
|---|---|
| `test_splits.py` | `splits.py` cuts the test file exactly as `main_train.py` |
| `test_decision_rule.py` | the single decision rule equals the per-model copies it replaced |
| `evaluation/` | the port of ipal_evaluate (its own tests and reference output), the array-to-IPAL conversion and `tools/evaluate_detectors.py` |
