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

## Quick start

One command, `python3 -m icsdare`, for every stage (run it from the repository root;
`python3 -m icsdare <command> --help` for the options). A detector is always named by its
folder, `--model-dir models/<run>/`: its type, history, threshold and window come from its
`.json`.

```sh
python3 -m icsdare list                                           # datasets, detectors, attacks, methods
python3 -m icsdare data hai                                       # an open dataset (SWaT/WADI: data/README.md)
python3 -m icsdare train CNN SWAT-CLEAN --run-name my_cnn         # a neural detector (main_train.py)
python3 -m icsdare train MINMAX SWAT-CLEAN --run-name ipal_minmax # an IPAL baseline (main_train_baseline.py)
python3 -m icsdare evaluate --parts final models/swatchrono_cnn_s7
python3 -m icsdare attribute --model-dir models/swatchrono_cnn_s7
python3 -m icsdare attack --dataset SWAT-CLEAN --model-dir models/swatchrono_cnn_s7 --attack pgd_mse --goal evasion
python3 -m icsdare conceal --dataset SWAT-CLEAN --model-dir models/swatchrono_cnn_s7 --attack replay
python3 -m icsdare purify calibrate --help
```

A whole benchmark (detectors x evaluation, attribution, attacks, concealment, defenses)
from one JSON file, run here or on the cluster, and one table of every result:

```sh
python3 -m icsdare bench configs/bench_swat_example.json --plan    # the commands it will run
python3 -m icsdare bench configs/bench_swat_example.json           # run them (finished ones are skipped)
python3 -m icsdare bench configs/bench_swat_example.json --tasks tasks.txt   # or on Slurm:
sbatch --array=0-$(($(wc -l < tasks.txt) - 1))%4 --export=ALL,TASKS=$PWD/tasks.txt slurm/bench.sbatch
python3 -m icsdare results outputs/bench/swat_example             # results.csv: one row per stage x detector x item
```

The format of the configuration is in `icsdare/bench.py`; white-box attacks are left out
for the IPAL baselines, which have no gradients. The `main_*.py` scripts below remain the
commands `icsdare` runs, with the same options.

## Repository layout

```text
icsdare/                 the single entry point (python3 -m icsdare), the benchmark runner
                         and the results table
configs/                 benchmark configurations (configs/bench_swat_example.json)
main_train.py            train a detector, choose threshold and window (the reference)
main_train_baseline.py   train an IPAL baseline -> baselines/
main_attribution.py      attribution of alarms     -> attribution/
main_adversarial.py      gradient attacks            -> adversarial/
main_concealment.py      concealment attacks (Erba et al.) -> concealment/
main_purification.py     purification and its attacks -> purification/
main_train_diffusion.py, main_train_purifier.py   models used by the purifiers
main_data_cleaning.py    SWaT only: prints the Kolmogorov-Smirnov statistic of each feature
                         (training vs test), the analysis behind SWAT-CLEAN; no options
data_loader.py, utils.py, metrics.py   shared library modules
splits.py                tuning and final parts of a test file
attack_table.py          the dataset's attacks: rows, documented number, manipulated
                         features (data/*/attacks*.json; TEP: from the manipulation name)
detector/                the six neural detectors, their decision rule, and store.py (a
                         detector folder read by every command)
baselines/               six detectors of the IPAL framework (MinMax, Histogram, SteadyTime,
                         Autoregression, GeCo, Isolation Forest), not differentiable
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
| Detectors: AE, CNN, DNN, GRU, LSTM, LIN (and ID, the identity: output = input, a sanity baseline) | `main_train.py` | `detector/`, `data_loader.py`, `utils.py`, `metrics.py`, `splits.py` |
| IPAL baselines: MinMax, Histogram, SteadyTime, Autoregression, GeCo, Isolation Forest | `main_train_baseline.py` | [`baselines/`](baselines/README.md) |
| Evaluation of detectors (IPAL metrics) | `python3 -m tools.evaluate_detectors` | [`evaluation/`](evaluation/README.md) |
| The dataset's attacks and their manipulated features | `attack_table.py` | `data/{SWAT,WADI,BATADAL,HAI}/attacks.json`, `data/BATADAL/attacks_2.json`, [`data/README.md`](data/README.md) |
| Attribution (MSE, saliency, SmoothGrad, IG, EG, LEMNA, SHAP) and its evaluation protocol (Fung et al.'s timings, properties and synthetic benchmark; deletion and randomisation checks) | `main_attribution.py`, `tools/attribution_report.py` | [`attribution/`](attribution/README.md), [`EVALUATION.md`](attribution/EVALUATION.md) |
| Gradient attacks (FGSM, PGD variants, CorrShift) | `main_adversarial.py` | [`adversarial/`](adversarial/README.md) |
| Concealment attacks (replay, attacker autoencoder) | `main_concealment.py` | [`concealment/`](concealment/README.md) |
| Purification (DiffPure and others) and its attacks | `main_purification.py` | [`purification/`](purification/README.md) |
| Analysis scripts | `python3 -m tools.<script>` | [`tools/`](tools/README.md) |
| Cluster scripts (Slurm + Apptainer) | — | [`slurm/`](slurm/README.md) |

### Attacks and what the attacker knows

| Attack | Command | Attacker's knowledge of the detector | Changes |
|---|---|---|---|
| `pgd_mse`, `fgsm_mse`, `pgd_topk`, `pgd_margin`, `pgd_cw`, `pgd_kl`, `pgd_hinge` | `main_adversarial.py` | **white box**: gradients of the model | any cell of the attacked rows within an L∞ budget, past rows included (a worst case) |
| `corrshift` | `main_adversarial.py` | **black box**, queries returning anomaly scores | same budget |
| `corrshift_feva` | `main_adversarial.py` | **black box**, queries returning only alarms | one constant shift per batch of rows |
| replay, autoencoder (Erba et al. 2020) | `main_concealment.py`, `main_purification.py conceal` | **none**: recorded or learnt benign data only, no query | the controlled features of the attack rows, any value in the normal range |
| PGD + EOT against a defense | `main_purification.py attack --gradient full / surrogate / bpda` | **white box** of detector and purifier (exact, approximated, BPDA) | as `pgd_*` |
| defense-blind PGD | `main_purification.py attack --gradient blind` | **white box** of the detector only (does not know the purifier) | as `pgd_*` |
| white-box concealment (Erba & Tippenhauer 2023) | `main_purification.py evaluate --whitebox undefended / defended` | **white box**, of the undefended or of the defended detector | online, current reading only, continuous sensors of the controlled stage |

The IPAL baselines have no gradients: the white-box attacks, gradient attribution and
purification do not apply to them (the commands refuse, `icsdare bench` leaves them out);
`corrshift`, `corrshift_feva`, concealment, evaluation and the MSE / LEMNA attribution do.
`main_adversarial.py` writes the knowledge of each run in `summary.csv`
(`threat_model`: `white-box`, `black-box-scores`, `black-box-decisions`) together with the
quantity the attack optimises (`optimization_objective`).

The IPAL metrics (attacks detected, time to detection, separate false alarms, eTaPR,
affiliation, ...) are computed by every stage: `tools.evaluate_detectors` on clean data,
`main_adversarial.py` and `main_concealment.py` before and after each attack
(`ipal_metrics.json`, `ipal_before_*` / `ipal_after_*` columns), `main_purification.py
calibrate` for every defense and `evaluate --full-final` under concealment attacks. They
are computed on the final part of the test file, or on the whole file for TEP and
BATADAL-2 (`splits.evaluation_part`). Attack numbers are the documented ones everywhere
(`attack_table.py`).

The original repository's `main_eval.py` and `main_model_tuning.py` are in
[`legacy/`](legacy/README.md): they use a shuffled validation split and do **not**
reproduce the thresholds stored by `main_train.py`.

## How a detector decides

A model trained on normal data reconstructs (AE) or forecasts (the others) each row; the
score of a row is the mean squared error over the standardised features. A row is flagged
when all `w` scores of the window centred on it exceed `theta`, a percentile of the
scores on the validation part of the training file (`detector/detector.py`,
`detection_rule`). `main_train.py` chooses percentile and `w` on the first 30% of the test
file (the last 30% on BATADAL, whose first rows have no attack) with the metric of
`--detect_params_metrics` and, if given, an FPR cap (`--detect_params_max_fpr`; the
reference detectors used F1 and 0.05), and reports on the other 70% (`splits.py`; on SWaT
the final part starts at row 134 975). Training/validation splits are chronological.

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

Optional: `pip install pyyaml` for the YAML configurations of `main_concealment.py
--config`, `pip install shap` for the SHAP attribution.

Run every command **from the repository root** (relative paths `data/`, `models/`). The
tests need no data and no trained model:

```sh
python3 -m pytest                                  # tests/ (a few seconds)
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
| TEP | chemical process (simulated), 286 manipulations with known target | public, `python3 data/TEP/prepare_TEP.py train`, then `download` and `extract` (`data/TEP/README.md`) | `TEP`, `TEP:<manipulation>` |

The attacks of every test file, with their rows, documented numbers and manipulated
features, are in `data/*/attacks*.json` (`attack_table.py`; checked against the labels
by `tests/test_attack_table.py` and `tests/test_datasets.py`); the corrected SWaT and
WADI attack intervals are documented in `swat-corrections.md` and `wadi-corrections.md`.

`SWAT-CLEAN` and `WADI-CLEAN` are the same files with fewer features: the ones whose
distribution differs between training and test (Kolmogorov-Smirnov test) and, for SWaT,
also P202, P401, P404, P502, P601 and P603 are left out (34 of 51 SWaT features; the lists
are in `data_loader.py`). Pass these names as the dataset.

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

The baseline detectors (`baselines/`): IPAL (above) and, for GeCo, Wolsing, Wagner, Lux,
Wehrle, Henze, *GeCos Replacing Experts: Generalizable and Comprehensible Industrial
Intrusion Detection*, USENIX Security 2025.

The attribution methods (`attribution/`):

    @inproceedings{fung2024attributions,
      title =        {Attributions for {ML}-based {ICS} Anomaly Detection: From Theory to Practice},
      author =       {Clement Fung and Eric Zeng and Lujo Bauer},
      booktitle =    {Network and Distributed System Security Symposium (NDSS)},
      doi =          {10.14722/ndss.2024.23216},
      year =         {2024},
    }

The other works the code implements, ports or ships, to cite when the corresponding part
is used:

| Part | Work |
|---|---|
| concealment attacks (`concealment/`, `purification/concealment_eval.py`) | Erba, Taormina, Galelli, Pogliani, Carminati, Zanero, Tippenhauer, *Constrained Concealment Attacks against Reconstruction-based Anomaly Detectors in Industrial Control Systems*, ACSAC 2020, doi 10.1145/3427228.3427660; Erba, Tippenhauer, *White-Box Concealment Attacks Against Anomaly Detectors for Cyber-Physical Systems*, DIMVA 2023, doi 10.1007/978-3-031-35504-2_6 |
| CorrShift attack (`adversarial/attacks/corrshift_feva.py`) | Ghosh, Meshram, Karch, Haas, Zhang, Singh, *FEVA-ICS: Benchmarking Adversarial Robustness of Machine Learning-based Intrusion Detection Systems in Industrial Control Systems*, CPSS 2026, doi 10.1145/3775042.3807884 |
| diffusion purification (`purification/`) | Nie, Guo, Huang, Xiao, Vahdat, Anandkumar, *Diffusion Models for Adversarial Purification*, ICML 2022, arXiv 2205.07460; Lee, Kim, *Robust Evaluation of Diffusion-Based Adversarial Purification*, ICCV 2023, doi 10.1109/ICCV51070.2023.00019 |
| BATADAL data | Taormina et al., *The Battle of the Attack Detection Algorithms*, J. Water Resour. Plann. Manage. 2018, doi 10.1061/(ASCE)WR.1943-5452.0000969, in the re-simulation of Erba et al. 2020 (above) |
| HAI | Shin, Lee, Yun, Min, *Two ICS Security Datasets and Anomaly Detection Contest on the HIL-Based Augmented ICS Testbed*, CSET 2021, doi 10.1145/3474718.3474719 |
| TEP manipulations | Fung, Zeng, Bauer, *Dataset of Manipulations on the Tennessee Eastman Process*, KiltHub, doi 10.1184/R1/23805552 (with the NDSS 2024 paper above) |
| time-aware metrics (`evaluation/`) | the references in [`evaluation/README.md`](evaluation/README.md) |

Licence: MIT (`LICENSE`, from the original repository); files adapted from Apache-2.0
sources keep their header (text in `LICENSE-APACHE-2.0`); third-party code and data and
their licences are listed in `NOTICE`; `CITATION.cff` has the citation metadata.

Works that use SWaT or WADI must credit "iTrust, Centre for Research in Cyber Security,
Singapore University of Technology and Design".
