# IPAL-style evaluation

The metrics of [ipal_evaluate](https://github.com/ipal-ids/ipal_evaluate) v1.3.2 (commit
`fd247ac`, MIT licence, `LICENSE-ipal_evaluate`), the evaluation tool of the IPAL framework
for industrial intrusion detection (Wolsing et al., RAID 2022), ported into this
repository. It answers the questions that the row-by-row F1 of `main_train.py` does not:
how many attacks are detected at all, how late, with how many separate false alarms.

## What is in it

| Path | Content |
|---|---|
| `metrics/` | the metrics of ipal_evaluate, one module per family (code unchanged except imports, see below) |
| `core.py` | the evaluation loop and the dataset checks of `ipal-evaluate` |
| `cli.py`, `__main__.py` | `python3 -m evaluation`: the `ipal-evaluate` command, same options and output |
| `adapters.py` | from this repository's arrays (one label and one decision per row) to IPAL messages and attack files, and to metrics; `evaluate_part` (one part of a test file) and `SUMMARY` (the columns of every table) |
| `settings.py` | the metric parameters of ipal-evaluate (F-score betas, eTaPR, BATADAL, NAB) |
| `third_party/` | eTaPR 22.6.1 (Hwang et al.) and affiliation-metrics-py (Huet et al.), both MIT, used by two metrics |

## The metrics

All are computed on one part of the test file (tuning or final, see `splits.py`). The
keys are those of ipal-evaluate's JSON output.

| Family | Keys | What they say |
|---|---|---|
| Point-based | `tp`, `fp`, `tn`, `fn`, `Accuracy`, `Precision`, `Inverse-Precision`, `Recall`, `Inverse-Recall`, `Fallout` (FPR), `Missrate`, `Informedness`, `Markedness`, `F0.1` … `F10`, `MCC`, `Jaccard-Index`, `Jaccard-Distance` | row by row, like `main_train.py`; long attacks weigh more |
| Scenarios | `Detected-Scenarios`, `Detected-Scenarios-Percent`, `Scenario-Recall` | which attacks have at least one alarm; recall of each attack |
| Time | `Detection-Delay`, `Average-Time-to-Detection`, `Penalty-Score` | delay from the start of each detected attack to its first alarm (rows = seconds on SWaT); total length of alarms outside attacks |
| Alarms | `TPA`, `FPA` | number of continuous alarms that overlap an attack / that do not |
| Time-aware | `eTaP`, `eTaR`, `eTaF*` (Hwang et al. 2022), `BATADAL-TTD`, `BATADAL-CLF`, `BATADAL`, `NAB-score-default`, `-low-fp`, `-low-fn`, `Affiliation-Precision`, `-Recall`, `-F*` | precision and recall over attack intervals instead of rows |

The descriptions of every metric are in the `_description` field of its class.

## How to use it

From arrays (one value per row of a test file):

```python
from evaluation import evaluate_arrays
metrics = evaluate_arrays(attack_mask, flagged)   # attack_mask, flagged: bool arrays
metrics["Detected-Scenarios-Percent"], metrics["eTaF1"]
```

On one part of a test file, with the decision of every row and the documented attack
numbers (what the rest of the repository calls):

```python
import attack_table
from evaluation import evaluate_part, summary
ids = attack_table.row_ids("SWAT-CLEAN", attack_mask)              # checked against the labels
metrics, records, attacks = evaluate_part(flagged, ids, "SWAT-CLEAN", "final", first, last)
summary(metrics)                                                     # the SUMMARY columns
```

On trained detectors, clean data (one IPAL file, attack file and metrics file per model and
part, plus summary tables):

```sh
python3 -m tools.evaluate_detectors --parts tune final models/swatchrono_*   # local
sbatch slurm/evaluate_detectors.sbatch                                      # cluster
```

On IPAL files, exactly like `ipal-evaluate`:

```sh
python3 -m evaluation outputs/evaluation/swatchrono_ae_s7/final.ipal.gz \
    --attacks outputs/evaluation/swatchrono_ae_s7/final.attacks.json
```

Conventions of the files written here (`adapters.py`): `timestamp` is the row of the test
file (one row per second on SWaT and WADI, every 15 minutes on this repository's
BATADAL); attack ids are the documented attack numbers of `attack_table.py` (SWaT, WADI,
BATADAL, HAI: the same ids as IPAL's own attack files; TEP: 1, the one manipulation of
the file), or 1, 2, … over the whole test file
for a dataset without a table, so an attack has the same id in the tuning and in the
final part; `malicious` is the attack id or `false`; attack ends
are inclusive, as in IPAL. The files hold only `id`, `timestamp`, `malicious` and `ids`,
never a reading of the plant, so they can be shared without the dataset's restrictions.

## Where the repository uses it

| Stage | Command | Output |
|---|---|---|
| detectors, clean data | `python3 -m tools.evaluate_detectors` | `outputs/evaluation/<model>/<part>.{ipal.gz,attacks.json,metrics.json}`, `summary_<part>.csv` |
| gradient attacks | `main_adversarial.py` | `<run>/<attack>/<goal>/ipal_metrics.json` (the part of `splits.evaluation_part`: the final part, the whole file for TEP and BATADAL-2; clean and attacked series); `ipal_before_*`, `ipal_after_*` in `summary.csv` |
| concealment attacks | `main_concealment.py` | `<config>/ipal_metrics.json`; `ipal_before_*`, `ipal_after_*` in `comparison.csv` |
| purification, clean data | `main_purification.py calibrate` | `final_draws_ipal` in each calibration record; `final_scenarios`, `final_ttd`, `final_fpa`, `final_etaf1` in `summary.csv` |
| purification, concealment attacks | `main_purification.py evaluate --full-final` | `ipal_*` (mean and std over the draws) per attack in `summary.json`; columns of `table_concealment.csv` |

The headline columns (`ipal_before_*`, `ipal_after_*`) are F1, Detected-Scenarios-Percent,
Average-Time-to-Detection, FPA, eTaF1 and Affiliation-F1; the JSON files hold every
metric. Unlike the F1 of `main_train.py`, the IPAL metrics keep the first `w - 1` rows
of the part (the detector's decision exists there too).

## Differences from ipal_evaluate

- Imports point inside this package; eTaPR and affiliation are copies in `third_party/`
  instead of pip packages. eTaPR's plotting module (it needs OpenCV) is left out: drawing
  graphs raises an error, metrics are unaffected.
- The standard-library `gzip` replaces `zlib_ng` (same file format).
- `nab_score.Nab.defines()` returned the three NAB keys as one comma-joined string, and the
  metric did not declare that it needs the attack file. Both are fixed; they only change
  the keys written when the metric is skipped.
- `ipal-tune`, `ipal-add-attacks` and the plotting commands are not ported.

## How it was checked

- `test_alarms.py`, `test_basic_metrics.py`, `test_data.py`, `test_jaccard.py`,
  `test_matthew_corr_coeff.py`, `test_nab_score.py`, `test_scenarios.py` and
  `test_tapr.py` in `tests/evaluation/` are ipal_evaluate's own metric tests (imports
  changed only).
- `tests/evaluation/test_ipal_snapshot.py` compares `python3 -m evaluation` with
  ipal_evaluate's reference output on its test file 2. The other three reference files
  (450 000 rows each, too large for this repository) were compared once, in December 2026:
  49 metrics each, no difference.
- `tests/evaluation/test_adapters.py` and `test_evaluate_detectors.py` check the
  conversion from arrays and that the written files give back the same metrics.
- `tests/evaluation/test_hooks.py` checks that the IPAL metrics written by the
  adversarial, concealment and purification code equal `evaluate_part` on the same
  decisions.

Run them with `python3 -m pytest tests/evaluation`.

## Cite

```bibtex
@inproceedings{wolsing2022ipal,
  author    = {Wolsing, Konrad and Wagner, Eric and Saillard, Antoine and Henze, Martin},
  title     = {{IPAL}: Breaking up Silos of Protocol-dependent and Domain-specific Industrial Intrusion Detection Systems},
  booktitle = {25th International Symposium on Research in Attacks, Intrusions and Defenses (RAID)},
  year      = {2022},
  doi       = {10.1145/3545948.3545968}
}
@article{lamberts2023sok,
  author  = {Lamberts, Olav and Wolsing, Konrad and Wagner, Eric and Pennekamp, Jan and Bauer, Jan and Wehrle, Klaus and Henze, Martin},
  title   = {{SoK}: Evaluations in Industrial Intrusion Detection Research},
  journal = {Journal of Systems Research},
  year    = {2023},
  doi     = {10.5070/SR33162445}
}
```

and, for the time-aware metrics used in a paper, their own references (eTaPR: Hwang et
al., SAC 2022, doi 10.1145/3477314.3507024; NAB: Lavin and Ahmad, ICMLA 2015, doi
10.1109/ICMLA.2015.141; affiliation: Huet et al., KDD 2022, doi 10.1145/3534678.3539339;
BATADAL: Taormina et al., J. Water Resour. Plann. Manage. 2018, doi
10.1061/(ASCE)WR.1943-5452.0000969).
