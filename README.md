# ICS-DARE

**D**etection, **A**ttribution, **R**obustness and **E**valuation of anomaly detectors
for industrial control systems: a benchmark and framework for deep-learning detectors on
SWaT, WADI, BATADAL, HAI and the Tennessee Eastman Process, in four stages that work on
the same detectors, the same attacks and the same metrics:

1. **detect**: six detectors, trained and evaluated with IPAL's metrics;
2. **attribute**: which feature an alarm blames, against the feature the attack manipulated;
3. **attack**: adversarial (gradient) and concealment attacks against the detectors;
4. **defend**: adversarial purification, evaluated against those attacks.

This repository started as a fork of `pwwl/ics-anomaly-detection` (its history is kept).
The detectors and the training code come from
[`pwwl/ics-anomaly-detection`](https://github.com/pwwl/ics-anomaly-detection)
(Fung et al., ESORICS 2022), the attribution methods from
[`pwwl/ics-anomaly-attribution`](https://github.com/pwwl/ics-anomaly-attribution)
(Fung et al., NDSS 2024), the evaluation from
[`ipal_evaluate`](https://github.com/ipal-ids/ipal_evaluate) and the attack descriptions
from [`ipal_datasets`](https://github.com/ipal-ids/ipal_datasets) (Wolsing et al., RAID
2022); see [Cite](#cite). This repository adds a corrected attack suite (after Erba et
al. and the FEVA-ICS benchmark), the concealment attacks of Erba et al., and
diffusion-based and other purification methods.

```text
                 attack_table.py: the dataset's attacks and the features they manipulate
                                            |
  detector/ --> attribution/ --> adversarial/, concealment/ --> purification/
      |              |                     |                         |
      +--------------+------ evaluation/ (IPAL metrics) -------------+
             on the clean, the attacked and the purified series
```

## Repository layout

```text
main_train.py            train a detector, choose threshold and window (the reference)
main_attribution.py      attribution of alarms     -> attribution/
main_adversarial.py      gradient attacks            -> adversarial/
main_concealment.py      concealment attacks (Erba et al.) -> concealment/
main_purification.py     purification and its attacks -> purification/
main_train_diffusion.py, main_train_purifier.py   models used by the purifiers
main_data_cleaning.py    the Kolmogorov-Smirnov test behind the *-CLEAN datasets
data_loader.py, utils.py, metrics.py   shared library modules
splits.py                tuning and final parts of a test file
attack_table.py          the dataset's attacks: rows, documented number, manipulated
                         features (data/<DATASET>/attacks.json)
detector/                the six detectors and their decision rule
attribution/             attribution methods (Fung et al. NDSS 2024, ported to TF2)
evaluation/              IPAL-style evaluation (ipal_evaluate, ported): point, scenario
                         and time-aware metrics, `python3 -m evaluation`
tools/                   analysis scripts, `python3 -m tools.<script>`
slurm/                   cluster scripts (Slurm + Apptainer)
tests/                   tests that need no dataset, `python3 -m pytest`
legacy/                  scripts of the original repository, reference only
data/                    dataset preparation (the data are not tracked)
models/                  the 18 reference detectors and their scaler
outputs/, plots/, npys/  working folders written by the scripts (not tracked)
```

| Part | Entry point | Package / docs |
|---|---|---|
| Detectors: AE, CNN, DNN, GRU, LSTM, LIN | `main_train.py` | `detector/`, `data_loader.py`, `utils.py`, `metrics.py`, `splits.py` |
| Evaluation of detectors (IPAL metrics) | `python3 -m tools.evaluate_detectors` | [`evaluation/`](evaluation/README.md) |
| The dataset's attacks and their manipulated features | `attack_table.py` | `data/{SWAT,WADI,BATADAL}/attacks.json`, [`data/README.md`](data/README.md) |
| Attribution (MSE, saliency, SmoothGrad, IG, EG, LEMNA, SHAP) | `main_attribution.py` | [`attribution/`](attribution/README.md) |
| Gradient attacks (FGSM, PGD variants, CorrShift) | `main_adversarial.py` | [`adversarial/`](adversarial/README.md) |
| Concealment attacks (replay, attacker autoencoder) | `main_concealment.py` | [`concealment/`](concealment/README.md) |
| Purification (DiffPure and others) and its attacks | `main_purification.py` | [`purification/`](purification/README.md) |

The IPAL metrics (attacks detected, time to detection, separate false alarms, eTaPR,
affiliation, ...) are computed by every stage: `tools.evaluate_detectors` on clean data,
`main_adversarial.py` and `main_concealment.py` before and after each attack
(`ipal_metrics.json`, `ipal_before_*` / `ipal_after_*` columns), `main_purification.py
calibrate` for every defense and `evaluate --full-final` under concealment attacks. Attack
numbers are the documented ones everywhere (`attack_table.py`).
| Analysis scripts | `python3 -m tools.<script>` | [`tools/`](tools/README.md) |
| Cluster scripts (Slurm + Apptainer) | — | [`slurm/`](slurm/README.md) |

The original repository's `main_eval.py` and `main_model_tuning.py` are in
[`legacy/`](legacy/README.md): they use a shuffled validation split and do **not**
reproduce the thresholds stored by `main_train.py`.

## How a detector decides

A model trained on normal data reconstructs (AE) or forecasts (the others) each row; the
score of a row is the mean squared error over the standardised features. A row is flagged
when all `w` scores of the window centred on it exceed `theta`, a percentile of the
scores on the validation part of the training file (`detector/detector.py`,
`detection_rule`). `main_train.py` chooses percentile and `w` on the first 30% of the test
file (F1, FPR at most 0.05) and reports on the other 70% (`splits.py`; on SWaT the final
part starts at row 134 975). Training/validation splits are chronological.

## Installation

The experiments run on the cluster in a container (`slurm/README.md`): Python 3.10 and
TensorFlow 2.12, the versions pinned in `requirements.txt`. To get the same environment on
a computer with Python 3.10:

```sh
python3.10 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

With a newer Python, install the same packages without versions (the tests pass with
TensorFlow 2.22 and NumPy 2 on Python 3.12):

```sh
python3 -m venv venv && source venv/bin/activate
pip install tensorflow scikit-learn pandas scipy matplotlib h5py pytest
```

Run every command **from the repository root** (relative paths `data/`, `models/`). The
tests need no data and no trained model:

```sh
python3 -m pytest                                  # tests/ (seconds)
python -m purification.tests.test_schedule         # and the other five purification tests
python -m purification.tests.test_defended
python -m purification.tests.test_purifiers
python -m purification.tests.test_attack_smoke
python -m purification.tests.test_variants
python -m purification.tests.test_concealment_eval # about twenty minutes
```

## Data

No dataset is in the repository: [`data/README.md`](data/README.md) says, for each one,
who distributes it, how to obtain it and how to prepare it.

| Dataset | Process | Access | Names in the code |
|---|---|---|---|
| SWaT | water treatment | request to iTrust (form with an institutional e-mail, everyone requests their own copy) | `SWAT`, `SWAT-CLEAN` |
| WADI | water distribution | request to iTrust (same form) | `WADI`, `WADI-CLEAN` |
| BATADAL | water distribution (simulated) | included (`cd data && tar -xvf BATADAL.tar.gz`): Erba et al.'s 15-minute re-simulation | `BATADAL`, `BATADAL-2`, `BATADAL-2-WB` |
| HAI 21.03 | boiler, turbine, water treatment + HIL | public, `python3 data/HAI/prepare_HAI.py` | `HAI` |
| TEP | chemical process (simulated), 286 manipulations with known target | public, `python3 data/TEP/prepare_TEP.py` | `TEP`, `TEP:<manipulation>` |

The attacks of every test file, with their rows, documented numbers and manipulated
features, are in `data/*/attacks*.json` (`attack_table.py`; checked against the labels
by `tests/test_attack_table.py` and `tests/test_datasets.py`); the corrected SWaT and
WADI attack intervals are documented in `swat-corrections.md` and `wadi-corrections.md`.

`SWAT-CLEAN` and `WADI-CLEAN` are the same files without the features whose
distribution differs between training and test (Kolmogorov-Smirnov test); pass these
names as the dataset.

## Trained models

`models/swatchrono_<arch>_s<seed>/` holds the 18 reference detectors (6 architectures x
training seeds 7, 21, 42, SWAT-CLEAN) and `models/SWAT-CLEAN_scaler.pkl` their scaler; see
`models/README.md`. The diffusion model of the purification experiments is not in the
repository: train it with `main_train_diffusion.py`.

## Typical workflow

```sh
# 1. train a detector (not needed for the reference detectors)
bash setup_run_name.sh my_ae
python3 main_train.py AE SWAT-CLEAN --run_name my_ae --seed 7 \
    --ae_model_params_layers 5 --ae_model_params_cf 3.0 --train_params_epochs 100 \
    --detect_params_metrics F1 --detect_params_max_fpr 0.05 \
    --detect_params_percentile 0.98 0.99 0.995 0.999 0.9995 0.9999 \
    --detect_params_windows 1 3 5 10 20 30

# 2. check that a stored detector is reproduced on this machine ("reproduces stored: YES")
python3 -m tools.retune_thresholds models/swatchrono_ae_s7

# 3. evaluate it without attacker: point, scenario and time-aware metrics (evaluation/README.md)
python3 -m tools.evaluate_detectors --parts tune final models/swatchrono_ae_s7

# 4. which feature does each alarm blame? (attribution/README.md)
python3 main_attribution.py --model-dir models/swatchrono_cnn_s7

# 5. attack it (theta and window from the model's .json): adversarial/README.md
python3 main_adversarial.py --dataset SWAT-CLEAN --model-type AE \
    --model-path models/swatchrono_ae_s7/AE-SWAT-CLEAN-l5-cf3.0.h5 \
    --instance-threshold 0.1307833252882421 --detection-window 20 --sanity-check

# 6. defend it and attack the defense: purification/README.md
python3 main_purification.py calibrate --help
```

The full experiments run on a Slurm cluster: [`slurm/README.md`](slurm/README.md).

## Cite

The detectors and the original code:

    @inproceedings{fung22-ics-anomaly-detection,
      title =        {Perspectives from a comprehensive evaluation of reconstruction-based anomaly detection in industrial control systems},
      author =       {Clement Fung and Shreya Srinarasi and Keane Lucas and Hay Bryan Phee and Lujo Bauer},
      booktitle =    {ESORICS 2022: 27th European Symposium on Research in Computer Security},
      url =          {https://www.ece.cmu.edu/~lbauer/papers/2022/esorics2022-ics-anomaly-detection.pdf},
      year =         {2022},
    }

The evaluation metrics (`evaluation/`, see its README for the references of each metric):

    @inproceedings{wolsing2022ipal,
      title =        {{IPAL}: Breaking up Silos of Protocol-dependent and Domain-specific Industrial Intrusion Detection Systems},
      author =       {Konrad Wolsing and Eric Wagner and Antoine Saillard and Martin Henze},
      booktitle =    {25th International Symposium on Research in Attacks, Intrusions and Defenses (RAID)},
      doi =          {10.1145/3545948.3545968},
      year =         {2022},
    }

The attribution methods (`attribution/`):

    @inproceedings{fung2024attributions,
      title =        {Attributions for {ML}-based {ICS} Anomaly Detection: From Theory to Practice},
      author =       {Clement Fung and Eric Zeng and Lujo Bauer},
      booktitle =    {Network and Distributed System Security Symposium (NDSS)},
      doi =          {10.14722/ndss.2024.23216},
      year =         {2024},
    }

Licence: MIT (`LICENSE`, from the original repository); third-party code and data and
their licences are listed in `NOTICE`; `CITATION.cff` has the citation metadata.

Works that use SWaT or WADI must credit "iTrust, Centre for Research in Cyber Security,
Singapore University of Technology and Design".
