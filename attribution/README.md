# Attribution

When a detector raises an alarm, which feature is to blame? This package gives, for a
scored row, a score per feature, and measures how high the feature the attack actually
manipulated is ranked. Methods and evaluation are those of

> Clement Fung, Eric Zeng, Lujo Bauer. *Attributions for ML-based ICS Anomaly Detection:
> From Theory to Practice.* NDSS 2024. Code: [pwwl/ics-anomaly-attribution](https://github.com/pwwl/ics-anomaly-attribution)
> (commit `91e6947`, Apache-2.0, the same authors and code base as this repository's
> upstream).

ported from TensorFlow 1 to TensorFlow 2 and from CNN/GRU/LSTM to all six detectors of
this repository (AE, CNN, DNN, GRU, LSTM, LIN). The ground truth, the features each attack
manipulates, is `attack_table.py` (`data/<DATASET>/attacks*.json`, `manipulations`):
SWaT and WADI with the targets of Fung et al., BATADAL and HAI with the attack points of
IPAL, and the 286 **TEP manipulations** of Fung et al. (`data/TEP/README.md`), where the
manipulated feature, pattern and magnitude are known by construction: the main benchmark
of the paper, run with `slurm/tep_manipulations.sbatch` and summarised with
`python3 -m tools.attribution_summary outputs/attribution --by model_type pattern magnitude`.

| File | Content |
|---|---|
| `explain.py` | `DetectorExplainer`: the methods on one detector; benign windows for the baselines |
| `ranking.py` | rank of the manipulated feature, the four timing statistics, the ensemble |
| `../main_attribution.py` | every attack x method x timing for one detector; CSV tables |
| `../slurm/attribution.sbatch` | the same on the cluster, one array task per detector |

## What is explained

For a scored row *t* the detector reads an input window (AE: `x[t]`; LIN: `x[t-1]`;
CNN, DNN, GRU, LSTM: `x[t-h .. t-1]`) and its anomaly score is the mean squared error
between its prediction and the observed row `x[t]`. As in Fung et al. the observed row is
held fixed and the attribution is over the input window, an array (L, d); the per-feature
score is the sum of its absolute values over the L rows.

| Method | What it computes | Settings (as Fung et al.) |
|---|---|---|
| `MSE` | squared error of each feature at *t*: the baseline every method is compared with | – |
| `SM` | saliency: gradient of the score w.r.t. the input, times the input | – |
| `SG` | SmoothGrad: gradient averaged over noisy inputs, times the input | 50 copies, σ = √(0.1 (max − min)) of the window |
| `IG` | integrated gradients from the mean benign window | 200 steps (left Riemann sum) |
| `EG` | expected gradients: baselines drawn from benign windows, random interpolation point | 200 samples from 500 windows |
| `LEMNA` | 100 Gaussian perturbations of the input (σ 0.05); the squared errors regressed on them with an L1 penalty; the coefficients of the feature with the largest error. **Read the warning below** | as Fung et al.'s code (`--lemna-solver fung`) |
| `SHAP` | DeepSHAP of the prediction of the feature with the largest error | needs `pip install shap` (not in the container) |

Benign windows: 5000 evenly spaced over the last 20% of the training file (the
validation part of `main_train.py`); the IG baseline is their mean, EG and SHAP draw from
500 of them.

## How it is evaluated

For each attack, `--samples` (150) consecutive scored rows are explained:

* **ideal** timing: from the first row of the attack (a perfect detector);
* **real** timing: from the detector's first alarm inside the attack (threshold and
  window of the model `.json`); an attack without alarms is *missed* and not explained.

For each manipulated feature, the rank among all features (1 = top) gives four numbers:
`rank_first` (at the first explained row), `rank_mean`, `rank_best` (over the rows) and
`rank_tavg` (rank of the time-averaged, row-normalised scores). The `ensemble` method is
the sum of the normalised scores of `--ensemble` (default MSE, SM, LEMNA: Fung et al.'s
"slice" average). Because of what LEMNA measures (below), `--ensemble MSE SM` leaves it out.

```sh
python3 main_attribution.py --model-dir models/swatchrono_cnn_s7                 # all attacks, 6 methods
python3 main_attribution.py --model-dir models/swatchrono_cnn_s7 --methods MSE SM --attacks 1 8 28
sbatch --array=0-17 slurm/attribution.sbatch                                     # the 18 detectors
```

Output in `outputs/attribution/<model>/<dataset>/clean/`: `ranks.csv` (one row per timing, attack,
feature, method), `summary.csv` (mean ranks, share ranked first and in the top 5),
`scores_<timing>.npz` (the per-feature scores of every explained row), `config.json`
(settings, missed attacks).

Options of `main_attribution.py` (all of `--help`):

| Option | Default | Meaning |
|---|---|---|
| `--model-dir` | required | folder of a trained detector (one `.json` and its `.h5`) |
| `--dataset` | `SWAT-CLEAN` | any dataset with an attack table: `SWAT`, `SWAT-CLEAN`, `WADI`, `WADI-CLEAN`, `BATADAL`, `BATADAL-2`, `BATADAL-2-WB`, `HAI`, `TEP`, `TEP:<manipulation>` (`data/README.md`) |
| `--methods` | `MSE SM SG IG EG LEMNA` | methods to run (`SHAP` needs `pip install shap`) |
| `--attacks` | all | documented attack numbers to explain |
| `--part` | `all` | explain only the attacks that start in `tune`, `final` or `all` of the test file; `all` includes the tuning part, where threshold and window were chosen |
| `--timing` | `ideal real` | from the attack start, from the first alarm |
| `--samples` | 150 | consecutive rows explained per attack (stopping at the attack end) |
| `--ensemble` | those of `MSE SM LEMNA` in `--methods` | methods averaged into `ensemble`; `--ensemble` alone: none |
| `--lemna-solver` | `fung` | `fung`: the computation of Fung et al.'s code; `exact`: the L1 problem to convergence (see LEMNA below) |
| `--series` | – | an attacked series (below) |
| `--out` | `outputs/attribution/<model>/<dataset>/<clean or series>` | output folder (`:` of `TEP:<m>` becomes `_`; a series gives `<its folder>_<its file name>`) |
| `--save-full` | off | also save the attributions over the input window, `full_<method>/<attack id>` in `scores_<timing>.npz` |
| `--batch`, `--seed` | 1024, 0 | gradient batch size; seed of the noise of SG, EG, LEMNA |

Attacks whose manipulated features are not recorded in the data (HAI 4, 5, 16, 25, 38)
are skipped and listed as `no_ground_truth` in `config.json`.

### Attribution under attack

`--series` explains an attacked series instead of the clean test file: the
`changed_rows.npz` of `main_adversarial.py --save-series changed`, or the `.npz` of
`main_purification.py conceal` / `evaluate --whitebox`. The detection (real timing) is
recomputed on the attacked series. Comparing `ranks.csv` of the clean and of the attacked
series shows whether an attack that does not evade the detector still moves the blame to
another feature; with a purified series, whether the defense gives the attribution back.

## Differences from ics-anomaly-attribution

* TensorFlow 2 (`GradientTape`, batched) instead of `K.gradients` in a TF1 graph; every
  detector of this repository, with its own input geometry (their forecasting models
  skipped one row between window and target; ours predict the next row).
* `EG` follows the definition (Erion et al.): the gradient times (input − baseline),
  averaged. The original multiplied the averaged gradient by the input.
* `LEMNA`: Fung et al.'s code fits `pygflasso.MultiTaskGFLasso` (graph-guided fused
  lasso, identity task graph, 100 iterations). `fung_gflasso` repeats that computation
  in code of this repository (`pygflasso` has no licence and is not copied); it gives
  the same numbers to rounding (tested on a stored result of `pygflasso`).
* Ranks: ties count against the feature (an all-zero attribution ranks it last); the
  original broke ties by `np.argsort` order.
* Rows: the explained rows stop at the end of the attack (the original went on into
  normal rows for attacks shorter than 150 rows); the detection point is the first
  alarm of the detector as deployed (threshold and window of the `.json`), not the
  0.9995 quantile of validation errors without window.
* Fixed in passing: the original normalised SHAP scores with the SM scores in
  `real_detection_timing` / `ideal_detection_timing`, and printed the MSE and SM mean
  ranks under each other's name.
* `LIME` and the counterfactual score generators are not ported.

## LEMNA: what it measures

The smoothing proximal gradient method behind the original LEMNA takes steps of size
1/L, where L includes (λ² + 2γ²)/μ with μ = 1/(2 · columns · tasks): about 8 · 10^5
for a window of 50 rows of 51 SWaT features, 3 · 10^6 for 200 rows of 53 TEP features,
so 100 steps from zero barely leave the first gradient, X'Y. On the TEP (a CNN, window of 200 rows × 53 features), the per-feature
LEMNA scores of the original computation correlate **1.000** with X'Y and with the
absolute input values: LEMNA as computed for the paper ranks the features by the size
of their (standardised) values in the window, not by how the detector responds to them.
Solved to convergence (`--lemna-solver exact`), the same L1 problem keeps 6 to 16 of the
10,600 coefficients and the manipulated feature has none, so it ranks last. Neither is
the LEMNA of Guo et al. (CCS 2018, a mixture regression with a fused lasso over time).
`--lemna-solver fung` (default) reproduces the paper; do not read it as a model
explanation. The check is `tests/attribution/test_attribution.py`
(`test_fung_gflasso_stays_at_the_first_gradient`).

## Checks

`tests/attribution/test_attribution.py`: gradients against finite differences (sequence,
AE, LIN geometry); integrated and expected gradients sum to the change of the score
(completeness); on a detector whose error depends only on the manipulated feature,
every method except LEMNA ranks it first; the original LEMNA computation is
reproduced and stays at the first gradient; the L1 fit satisfies its optimality
conditions; ranks and
timing statistics; `main_attribution.py` end to end, clean and under a (fake) attack.
Not yet run on the real detectors and data.

## Cite

```bibtex
@inproceedings{fung2024attributions,
  title     = {Attributions for {ML}-based {ICS} Anomaly Detection: From Theory to Practice},
  author    = {Fung, Clement and Zeng, Eric and Bauer, Lujo},
  booktitle = {Network and Distributed System Security Symposium (NDSS)},
  year      = {2024},
  doi       = {10.14722/ndss.2024.23216}
}
```
