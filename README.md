# Adversarial attacks and purification for ICS anomaly detectors

Benchmark of adversarial attacks against deep-learning anomaly detectors for industrial
control systems (SWaT, WADI, BATADAL), and of adversarial purification as a defense.

The detectors and the training code come from
[`pwwl/ics-anomaly-detection`](https://github.com/pwwl/ics-anomaly-detection)
(Fung et al., ESORICS 2022, see [Cite](#cite)). This fork adds a corrected attack suite
(after Erba et al. and the FEVA-ICS benchmark), the concealment attacks of Erba et al.,
and diffusion-based and other purification methods.

## What is in the repository

| Part | Entry point | Package / docs |
|---|---|---|
| Detectors: AE, CNN, DNN, GRU, LSTM, LIN | `main_train.py` | `detector/`, `data_loader.py`, `utils.py`, `metrics.py` |
| Gradient attacks (FGSM, PGD variants, CorrShift) | `main_adversarial.py` | [`adversarial/`](adversarial/README.md) |
| Concealment attacks (replay, attacker autoencoder) | `main_concealment.py` | [`concealment/`](concealment/README.md) |
| Purification (DiffPure and others) and its attacks | `main_purification.py` | [`purification/`](purification/README.md) |
| Cluster scripts (Slurm + Apptainer) | — | [`slurm/`](slurm/README.md) |

Other scripts in the root: `retune_thresholds.py` (threshold/window on a wider grid, also
the reproduction check of a trained detector), `per_attack_detection.py` (detection of
each labelled attack), `sweep_analysis.py` (tables of the evasion sweep),
`model_search_summary.py` (table of the trained detectors, for the hyperparameter search),
`main_train_diffusion.py` / `main_train_purifier.py` (models used by the purifiers),
`purification_report.py` / `purification_per_target.py` (tables of the purification
experiments), `main_data_cleaning.py` (the Kolmogorov-Smirnov test behind the `*-CLEAN`
datasets).

`main_eval.py` and `main_model_tuning.py` are the original repository's scripts. They
still use the original shuffled validation split and do **not** reproduce the thresholds
stored by `main_train.py`; they are kept for reference only.

## How a detector decides

A model trained on normal data reconstructs (AE) or forecasts (the others) each row; the
score of a row is the mean squared error over the standardised features. A row is flagged
when all `w` scores of the window centred on it exceed `theta`, a percentile of the
scores on the validation part of the training file. `main_train.py` chooses percentile
and `w` on the first 30% of the test file (F1, FPR at most 0.05) and reports on the other
70%. Training/validation splits are chronological.

## Installation

Python 3 with TensorFlow, scikit-learn, pandas, matplotlib and h5py. `requirements.txt`
pins the versions of the original repository (Python 3.8); with a recent Python, install
the packages unpinned:

```sh
python3 -m venv venv && source venv/bin/activate
pip install tensorflow scikit-learn pandas matplotlib h5py
```

Run every command **from the repository root** (relative paths `data/`, `models/`).
The tests of the purification code need no data and no trained model:

```sh
python -m purification.tests.test_schedule
python -m purification.tests.test_defended
python -m purification.tests.test_purifiers
python -m purification.tests.test_attack_smoke
python -m purification.tests.test_variants
python -m purification.tests.test_erba
```

## Data

BATADAL is included (`cd data && tar -xvf BATADAL.tar.gz`). SWaT and WADI must be
requested from iTrust (Singapore University of Technology and Design) with the
[request form](https://www.sutd.edu.sg/itrust/request-for-datasets/); their terms forbid
sharing the data, so every user makes their own request. Preparation: `data/SWAT/README.md`
and `data/WADI/README.md`. The corrected attack intervals are documented in
`swat-corrections.md` and `wadi-corrections.md`.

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
python3 retune_thresholds.py models/swatchrono_ae_s7

# 3. attack it (theta and window from the model's .json): adversarial/README.md
python3 main_adversarial.py --dataset SWAT-CLEAN --model-type AE \
    --model-path models/swatchrono_ae_s7/AE-SWAT-CLEAN-l5-cf3.0.h5 \
    --instance-threshold 0.1307833252882421 --detection-window 20 --sanity-check

# 4. defend it and attack the defense: purification/README.md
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

Works that use SWaT or WADI must credit "iTrust, Centre for Research in Cyber Security,
Singapore University of Technology and Design".
