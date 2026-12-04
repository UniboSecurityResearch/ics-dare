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
`python3 -m tools.attribution_report outputs/attribution` (Fung et al.'s tables, the
statistical tests and the other metrics of **`EVALUATION.md`**, the evaluation protocol
and its sources) or `python3 -m tools.attribution_summary outputs/attribution --by
model_type pattern magnitude`.

| File | Content |
|---|---|
| `explain.py` | `DetectorExplainer`: the methods on one detector; benign windows for the baselines |
| `lemna.py` | LEMNA of the paper (Guo et al.) |
| `shats.py` | ShaTS (Franco de la Peña et al. 2025): stratified Shapley values of feature groups; its detector is `../detector/bilstm.py` |
| `condattr.py` | conditional attribution, CondAttr (Mishra et al., ECML PKDD 2026): Shapley values against the nearest benign windows; its detector is `../detector/timevae.py` |
| `fm.py` | FM attribution (Avdalović et al. 2025): a factorization machine of the score; its detectors are Fung et al.'s CNN and LSTM |
| `lookback.py` | LOOKBACK: from the alarm, back over the whole history, the features ranked by when their own anomaly began (the root cause deviates first; the symptoms follow through the control loops) |
| `stagnn.py` | the explanation of STA-GNN (Koistinen et al. 2026): per-node errors and the attention graphs; its detector is `../detector/stagnn.py` |
| `ranking.py` | rank of the manipulated feature, the four timing statistics, AvgRank, Recall@k, stage scores, the β ensemble |
| `protocol.py` | timings, detection rule, deletion and model-randomisation checks, cause/symptom metrics against the attack-free twin |
| `properties.py` | feature type, process stage, magnitude of a manipulation |
| `EVALUATION.md` | the evaluation protocol and its sources |
| `../main_attribution.py` | every attack x method x timing for one detector; CSV tables |
| `../main_train_classifier.py` | ShaTS's supervised detector on TEP, cross-fitted over the attacked features |
| `../tools/attribution_synthetic.py` | the synthetic benchmark of Fung et al. (Appendix C) |
| `../tools/attribution_report.py` | Fung et al.'s tables and tests, Recall@k, stages, checks, over many runs |
| `../slurm/attribution.sbatch` | the same on the cluster, one array task per detector |

## What is explained

For a scored row *t* the detector reads an input window (AE: `x[t]`; LIN: `x[t-1]`;
CNN, DNN, GRU, LSTM, STAGNN: `x[t-h .. t-1]`) and its anomaly score is the mean squared
error between its prediction and the observed row `x[t]`. As in Fung et al. the observed
row is held fixed and the attribution is over the input window, an array (L, d); the
per-feature score is the sum of its absolute values over the L rows. Two detectors of
the later papers read a window that ends at the scored row, `x[t-h .. t]`: TVAE
(CondAttr's VAE) reconstructs it (score: the mean squared reconstruction error) and BILSTM
(ShaTS's classifier) outputs the probability of an attack (no per-feature error: MSE,
LEMNA-FUNG and SHAP do not apply and are skipped); for them the methods explain the
detector's function of the window as it is.

| Method | What it computes | Settings (as Fung et al.) |
|---|---|---|
| `MSE` | squared error of each feature at *t*: the baseline every method is compared with | – |
| `SM` | saliency: gradient of the score w.r.t. the input, times the input | – |
| `SG` | SmoothGrad: gradient averaged over noisy inputs, times the input | 50 copies, σ = √(0.1 (max − min)) of the window |
| `IG` | integrated gradients from the mean benign window | 200 steps (left Riemann sum) |
| `EG` | expected gradients: baselines drawn from benign windows, random interpolation point | 200 samples from 500 windows |
| `LEMNA` | LEMNA of Guo et al. (CCS 2018): copies of the input with random values nullified, a mixture of linear regressions of the anomaly score with a fused lasso over time, fitted by EM; the component of the input; coefficient × value (`attribution/lemna.py`) | 500 samples, 6 components (the paper's N and K); first `--lemna-rows` rows |
| `LEMNA-FUNG` | **legacy, wrong**: what Fung et al.'s code calls LEMNA, kept only to reproduce their numbers; it returns the input values (see below) | 100 Gaussian perturbations (σ 0.05), as their code |
| `SHAP` | DeepSHAP of the prediction of the feature with the largest error (Fung et al.) | needs the `shap` package (`pip install shap`; on the cluster `.pylibs`, see `slurm/tep_manipulations.sbatch`), skipped without it; first `--lemna-rows` rows (about 10 s per row on the CPU) |
| `SHATS` | ShaTS (Franco de la Peña et al., arXiv 2506.01450, `shats.py`): Shapley values of one group per feature, stratified sampling of coalitions; absent features take the values of random benign windows; explains the classifier's probability (BILSTM) or the anomaly probability sigmoid(5 (score − θ)) | 20 × features coalitions (their m = 20\|G\|), `--shats-background` 100 windows (theirs 500); first `--lemna-rows` rows |
| `CONDATTR` | conditional attribution (Mishra et al., ECML PKDD 2026, `condattr.py`): the same Shapley estimator, the background being the 3 benign windows nearest to the explained one in the latent space of a temporal VAE (the detector's own encoder for TVAE; or UMAP, or the raw window); negative values set to 0 | their code: K = 3, ShaTS's m = 5, VAE latent 8, hidden 50/100/200; first `--lemna-rows` rows |
| `FM` | FM attribution (Avdalović et al., arXiv 2503.01229, `fm.py`): Gaussian offsets of the features (variance 0.05) over the window, a second-order factorization machine of the anomaly score (10 factors, L1), linear weights plus summed pairwise interactions (their eq. 9) | 500 samples, α = β = 0.5; first `--lemna-rows` rows (theirs: the 50 rows after the detection, averaged: `--lemna-rows 50`, report `--rank tavg`) |
| `STAGNN` | the explanation of STA-GNN (Koistinen et al., arXiv 2603.10676, `stagnn.py`): the per-node error, i.e. the squared error of each feature; only for the STA-GNN detector (skipped for the others). The attention and similarity graphs: `attribution.stagnn.graphs` | – |
| `LOOKBACK` | look back from the explained row over the whole series (`lookback.py`): per feature, the start of its current anomaly in the detector's per-feature error (smoothed, above its 99.5th percentile on benign validation data); earliest first. Uses neither the attack start nor the twin | `--lookback-smooth 20`, `--lookback-gap 20` rows |
| `LOOKBACK-ZR` | the same, a feature being abnormal if its error or its distance from the training mean is (a classifier: the distance alone) | as `LOOKBACK` |
| `VALUE` | reference, no detector: the input window in standard deviations from the training mean | – |
| `ZSCORE` | reference, no detector: the observed row in standard deviations from the training mean | – |
| `RANDOM` | reference: random scores (expected AvgRank 0.5) | – |

Benign windows: 5000 evenly spaced over the last 20% of the training file (the
validation part of `main_train.py`); the IG baseline is their mean, EG and SHAP draw from
500 of them.

## How it is evaluated

`EVALUATION.md` has the whole protocol and where each part comes from; in short. For each
attack, `--samples` (150) consecutive scored rows are explained from each `--timing`:

* **early**: from the first row of the attack (the input window ends at the attack
  start; called *ideal* before, the name is still accepted);
* **best-guess**: from where the input window starts at the attack start (Fung et al.);
* **practical**: from the detector's first alarm inside the attack (called *real*
  before); an attack without alarms is *missed* there. `--detection model` uses the
  threshold and window of the model `.json`, `--detection percentile` Fung et al.'s rule
  (the 99.95th percentile of the validation scores, no window);
* **practical+N**: N rows after the alarm (Fung et al.'s best ensemble: 25 to 50 s).

For each manipulated feature, the rank among all features (1 = top) gives four numbers:
`rank_first` (at the first explained row), `rank_mean`, `rank_best` (over the rows) and
`rank_tavg` (rank of the time-averaged, row-normalised scores); AvgRank is a rank divided
by the number of features. Each row of `ranks.csv` also has the properties Fung et al.
analyse (feature type, magnitude, single or multi-point), whether and when the attack is
detected, and the rank of the feature's process stage. The `ensemble` method is the sum
of the normalised scores of `--ensemble` (default: those of MSE, SM, LEMNA that are run;
over the rows all of them explained); `ensemble-b2.5` weights the methods other than MSE
by 2.5 on actuators (Fung et al.'s s_AVG-β, `--ensemble-beta`). Fung et al.'s "slice"
average was MSE, SM and their LEMNA: `--ensemble MSE SM LEMNA-FUNG` reproduces it.
`--deletion K` and `--randomization` check that an attribution explains the detector.

```sh
python3 main_attribution.py --model-dir models/swatchrono_cnn_s7                 # all attacks, 9 methods
python3 main_attribution.py --model-dir models/swatchrono_cnn_s7 --methods MSE SM --attacks 1 8 28
sbatch --array=0-17 slurm/attribution.sbatch                                     # the 18 detectors
python3 -m tools.attribution_report outputs/attribution                          # tables and tests
```

Output in `outputs/attribution/<model>/<dataset>/clean/`: `ranks.csv` (one row per timing,
attack, feature, method), `summary.csv` (AvgRank, mean ranks, share ranked first and in
the top 5 and 10), `deletion.csv` and `randomization.csv` (with those checks),
`scores_<timing>.npz` (the per-feature scores of every explained row), `config.json`
(settings, detection rule, feature types and stages, missed attacks).

Options of `main_attribution.py` (all of `--help`):

| Option | Default | Meaning |
|---|---|---|
| `--model-dir` | required | folder of a trained detector (one `.json` and its `.h5`) |
| `--dataset` | `SWAT-CLEAN` | any dataset with an attack table: `SWAT`, `SWAT-CLEAN`, `WADI`, `WADI-CLEAN`, `BATADAL`, `BATADAL-2`, `BATADAL-2-WB`, `HAI`, `TEP`, `TEP:<manipulation>` (`data/README.md`) |
| `--methods` | `MSE SM SG IG EG LEMNA VALUE ZSCORE RANDOM` | methods to run (`SHAP` needs `pip install shap`, skipped without it); an IPAL baseline: those without gradients |
| `--attacks` | all | documented attack numbers to explain |
| `--part` | `all` | explain only the attacks that start in `tune`, `final` or `all` of the test file; `all` includes the tuning part, where threshold and window were chosen |
| `--timing` | `early best-guess practical` | when to explain (above); `+N` for N rows later; `ideal` and `real` still mean `early` and `practical` |
| `--detection` | `model` | `model`: theta and window of the `.json`; `percentile`: Fung et al.'s rule |
| `--detection-percentile` | 99.95 | percentile of the validation scores for `--detection percentile` |
| `--samples` | 150 | consecutive rows explained per attack (stopping at the attack end) |
| `--ensemble` | those of `MSE SM LEMNA` in `--methods` | methods averaged into `ensemble`; `--ensemble` alone: none |
| `--ensemble-beta` | `1 2.5` | weight of the methods other than MSE on actuators; 1 is `ensemble`, others `ensemble-b<β>` |
| `--deletion`, `--deletion-rows`, `--deletion-reference` | 0 (off), 10, `pre-attack` | deletion check up to K features, on the first rows of each attack; the value a deleted feature takes (`pre-attack`, the training `mean`, or `twin`: the attack-free twin's value at the same row) |
| `--randomization`, `--randomization-rows` | off, 5 | model-randomisation check |
| `--lemna-rows` | 20 | LEMNA, SHATS, CONDATTR and FM explain only the first N rows of each attack (1 to 60 s per row on a CPU); 0: all of them |
| `--shats-background`, `--shats-subsets` | 100, 20 × features | ShaTS's background windows and coalitions |
| `--condattr-representation`, `--condattr-k`, `--condattr-stride`, `--condattr-bank` | `vae`, 3, 10, 20000 | where CondAttr looks for the nearest benign windows (the VAE is trained once per dataset and window length and cached in `models/condattr/`), how many, and the bank of benign windows (one every N training rows, at most M) |
| `--shapley-output` | `probability` | SHATS and CONDATTR explain the anomaly probability (the papers) or the raw score |
| `--twin`, `--symptom-threshold` | `auto`, 1.0 | the attack-free twin of the test series (`train`: the training file row by row, checked equal before the attack; `auto`: for TEP) and the size (std) of a symptom: adds `twin.csv` and the cause/symptom columns of `ranks.csv` (`EVALUATION.md`) |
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
  normal rows for attacks shorter than 150 rows); by default the detection point is the
  first alarm of the detector as deployed (threshold and window of the `.json`);
  `--detection percentile` is theirs (the 0.9995 quantile of validation errors, no
  window).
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
ranks and timing statistics; `main_attribution.py` end to end, clean and under a (fake)
attack. `tests/attribution/test_protocol.py`: the timings, feature types, stages and
magnitude, the β ensemble, Recall@k, the reference methods, deletion (deleting the
manipulated feature removes the anomaly), model randomisation, the synthetic benchmark,
the report's statistical tests, and the protocol options end to end.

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

## The papers after Fung et al.: methods, detectors, adaptation and licences

Each paper is in the benchmark twice: its attribution method runs on every detector, and
its detector is one more detector (`main_train.py` or `main_train_classifier.py`).

| Paper | Attribution | Detector | Train on TEP |
|---|---|---|---|
| ShaTS, Franco de la Peña et al., arXiv 2506.01450 (2025) | `SHATS`, `shats.py` | stacked bidirectional LSTM classifier, supervised (`BILSTM`, `detector/bilstm.py`) | `python3 main_train_classifier.py --run-name tep_bilstm_shats` |
| CondAttr, Mishra et al., ECML PKDD 2026 (arXiv 2604.17616) | `CONDATTR`, `condattr.py` | temporal VAE of a 50-row window (`TVAE`, `detector/timevae.py`) | `python3 main_train.py TVAE TEP --run-name tep_tvae_condattr --train-params-epochs 300` |
| FM attribution, Avdalović et al., arXiv 2503.01229 (2025) | `FM`, `fm.py` | Fung et al.'s CNN and LSTM ("following [8]": 2 layers, 64 units, 50 rows): `tep_cnn_fung`, `tep_lstm_fung` | as Fung et al. (`EVALUATION.md`) |
| STA-GNN, Koistinen et al., arXiv 2603.10676 (2026) | `STAGNN`, `stagnn.py` (per-node error, attention graphs) | spatio-temporal attention GNN forecaster (`STAGNN`, `detector/stagnn.py`) | `python3 main_train.py STAGNN TEP --run-name tep_stagnn_koistinen` |

**ShaTS's detector is supervised.** On TEP `main_train_classifier.py` cross-fits it: the
286 runs are grouped by the attacked feature, the groups split into two folds, and each
run is explained by the model trained on the other fold (no attack on the same feature
seen in training); `--model-dir models/tep_bilstm_shats` picks the fold of each run
(`folds.json`, `detector/store.py`). Their best hyperparameters (Table 3, in bold): 32
units, 2 layers, dropout 0.2, learning rate 0.001, 5 epochs, focal loss α = 1, γ = 2,
windows of 10 rows every 3 rows. Their eq. 6 gives the normal windows the weight 1 − α
= 0; the focal loss here weights both classes, α (1 − p_t)^γ BCE, the common
implementation whose defaults are these values.

**CondAttr's detector** is their TemporalVAE (trend and seasonality off, residual
connection on), trained on disjoint windows of 50 rows (stride 50) with their loss
(3 × reconstruction + KL); the score of a row is the reconstruction error of the window
ending at it, from the latent mean. CONDATTR on it retrieves the nearest benign windows
with the detector's own encoder, as their pipeline does; on the other detectors with a
VAE of the same architecture trained on their contexts (`models/condattr/`). Their
threshold (Youden's J on labelled attacks) is not used: every detector gets the same
thresholds.

**STA-GNN** has no public code; `detector/stagnn.py` follows the paper's equations
(module docstring) and its Table 3 (d = 128, 4 heads, top-k 6, weight decay 1e-4, prior
scale 10, temperature 0.9, window 6), and states what it had to choose (learning rate
1e-3, H H' scaled by 1/√d, β = 1, the temporal heads). It predicts the row after the
window, like GDN, which inspires it; its anomaly score is the mean per-node squared
error, the score of the other forecasters, so `STAGNN` equals `MSE` on it. Its conformal
threshold is not implemented.

**Adaptation of the Shapley methods to forecasters.** ShaTS and CondAttr explain
detectors whose explained window contains the scored time step (ShaTS: a classifier of
the window; CondAttr: a VAE that reconstructs it), as `BILSTM` and `TVAE` here. A
forecaster's score also depends on the observed row, which is outside its input window,
so a feature's Shapley group is its column in the input window **and** in the observed
row (`DetectorExplainer.context`; background and neighbours are such contexts too).
Replacing the manipulated feature only in the input window would leave the observed row
manipulated: the forecaster would then predict a normal value and its error would grow,
so the root cause would get a negative contribution. FM keeps the paper's perturbation
of the input window. The FM paper does not say how the d x n window becomes the input of
a factorization machine "of features": here each sample adds one offset per feature to
all its rows and the FM's inputs are these d offsets (``perturbation="cell"`` gives the
flattened alternative, which has more inputs than samples and ranks at random on TEP).

**Licences.** ``shats.py`` ports ``generate_subsets`` and ``estimate_m`` of ShaTS
(https://github.com/CyberDataLab/ShaTS, commit 56f1e6b, MIT License, Copyright (c) 2025
CyberDataLab); ``condattr.py`` and ``detector/timevae.py`` follow the estimator, the
retrieval, the wrapper and the TemporalVAE of CondAttr
(https://github.com/dfki-av/Conditional-Attribution-for-Root-Cause-Analysis-in-Time-Series-Anomaly-Detection,
commit 31e811e, MIT License, Copyright (c) 2026 Augmented Vision); both licences permit
this with the copyright notice, kept in the file headers. FM, STA-GNN and ShaTS's
detector are written from the papers (no code published for them).
