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
| `LEMNA` | LEMNA of Guo et al. (CCS 2018): copies of the input with random values nullified, a mixture of linear regressions of the anomaly score with a fused lasso over time, fitted by EM; the component of the input; coefficient × value (`attribution/lemna.py`) | 500 samples, 6 components (the paper's N and K); first `--lemna-rows` rows |
| `LEMNA-FUNG` | **legacy, wrong**: what Fung et al.'s code calls LEMNA, kept only to reproduce their numbers; it returns the input values (see below) | 100 Gaussian perturbations (σ 0.05), as their code |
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
the sum of the normalised scores of `--ensemble` (default: those of MSE, SM, LEMNA that
are run; over the rows all of them explained). Fung et al.'s "slice" average was MSE, SM
and their LEMNA: `--ensemble MSE SM LEMNA-FUNG` reproduces it.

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
| `--lemna-rows` | 20 | LEMNA explains only the first N rows of each attack (5 to 20 s per row on a CPU); 0: all of them |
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
* `LEMNA`: Fung et al.'s LEMNA is not LEMNA and does not explain the detector (next
  section). `LEMNA` here is the method of the LEMNA paper; theirs is `LEMNA-FUNG`
  (`fung_gflasso`, the same numbers as their `pygflasso` call to rounding, tested on a
  stored result of `pygflasso`, which has no licence and is not copied).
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

## LEMNA: the method of the paper, and what Fung et al.'s code computes instead

**What LEMNA is** (Guo et al., CCS 2018, Sections 4.2-4.3 and Appendix A; implemented
from the paper in `attribution/lemna.py`, no code of the authors). Around the input x,
N = 500 copies with a random subset of values nullified (0 in standardised units, the
training mean), as LIME does; the anomaly score of each copy; a mixture of K = 6 linear
regressions fitted by EM, where each regression's coefficients are estimated with a
fused lasso that ties the coefficients of the same feature at adjacent rows (the paper's
answer to the dependency between time steps); the component with the largest
responsibility for x is the local model. Two adaptations, both documented in the module:
the fused lasso in its penalised form with λ = √(n log p), the value of the third-party
code that calls R's `genlasso` (the paper gives the constrained form); and the
attribution is coefficient × value, the change of the local model's score if that value
were nullified, because the features are readings of different size (the paper ranks the
coefficients of byte or binary features; `lemna(..., output="coefficients")` gives
them). Checked: the fused lasso solution is optimal (no small move lowers the
objective) and a large penalty makes a feature's coefficients equal over time; EM
recovers two known linear regimes and assigns the input to its own; on a detector whose
error depends on one feature LEMNA ranks it first.

**What Fung et al.'s code computes** (`LEMNA-FUNG`, kept only to reproduce the paper).
It perturbs the input with Gaussian noise (σ 0.05), regresses the squared errors on
the raw perturbed values with `pygflasso`'s graph-guided fused lasso and the identity
task graph (so no fusion at all, no mixture), and keeps the task of the top-error
feature. The smoothing proximal gradient solver takes steps of size 1/L, with L about
8 · 10^5 for a window of 50 rows of 51 SWaT features and 3 · 10^6 for 200 rows of 53 TEP
features, and stops after 100 steps: it barely leaves the first gradient, X'Y. Since the
perturbations are small, X'Y is the input values times the mean error. On the TEP its
per-feature scores correlate **1.000** with the absolute input values: it ranks the
features by the size of their values in the window, not by their effect on the detector.
It can look right on attacks that push the manipulated value far from normal (on
`cons_p2s_s1` it ranks the manipulated feature 3rd), for that reason only. Results
obtained with it, in the paper included, measure input magnitudes.
(`test_fung_gflasso_stays_at_the_first_gradient`.)

**Cost and a limit shared by every method.** LEMNA takes 5 to 20 s per row on a CPU (6
weighted lasso fits per EM iteration, up to 20 iterations), hence `--lemna-rows`. Like
every method here except `MSE`, it explains the score through the input window with
the observed row held fixed (as Fung et al.): if the anomaly is only in the observed row,
nullifying the history of the manipulated feature does not change the score and no
window method can single it out; `MSE` does.

## Checks

`tests/attribution/test_attribution.py`: gradients against finite differences (sequence,
AE, LIN geometry); integrated and expected gradients sum to the change of the score
(completeness); on a detector whose error depends only on the manipulated feature,
every method ranks it first (LEMNA-FUNG excepted); LEMNA's fused lasso and mixture
(above); the original LEMNA computation is reproduced and stays at the first gradient;
ranks and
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
