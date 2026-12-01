# Scripts of the original repository

`main_eval.py` and `main_model_tuning.py` come from
[`pwwl/ics-anomaly-detection`](https://github.com/pwwl/ics-anomaly-detection). They still
split training and validation data at random (shuffled), so for the detectors trained in
this fork they choose a different threshold than `main_train.py` and do **not** reproduce
the values stored in `models/*/*.json`. Do not use them for new results.

They are kept only to compare with the original repository. Run them from the repository
root as modules, e.g. `python3 -m legacy.main_eval --help`.
