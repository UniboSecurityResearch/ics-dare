# Parameter reference (`main_adversarial.py`)

All CLI flags, grouped as in `adversarial/cli.py`. Defaults in parentheses. See
[README.md](README.md) for the operational workflow and [ATTACKS.md](ATTACKS.md) for the
detector/attack semantics. θ is the scalar instance threshold (`--instance-threshold*`),
E the set of selected targets detected on the clean series (the eligible set).

## Repository, model and data

| Flag | Description |
|---|---|
| `--dataset` (req.) | `BATADAL` / `SWAT` / `SWAT-CLEAN` / `WADI` / `WADI-CLEAN` / `HAI` / `TEP`, or a test file evaluated with the model and scaler of another dataset: `BATADAL-2` (BATADAL attacks 8-14), `BATADAL-2-WB` (the same series concealed by Erba et al.'s white-box attack), both with the BATADAL model; `TEP:<manipulation>` (one TEP manipulation) with the TEP model. See `data/README.md`. The scaler `models/<training dataset>_scaler.pkl` must exist (`main_train.py` writes it). |
| `--model-type` (req.) | `AE` (point: input = target = `X[t]`), `CNN` / `DNN` / `GRU` / `LSTM` (sequence: `X[t-h:t] -> X[t]`) or `LIN` (one-step: `X[t-1] -> X[t]`). |
| `--model-path` (req.) | Keras `.h5`/`.keras`/SavedModel, or a pickle exposing `predict()`. |
| `--history` (`None`) | History length `h` used in training. Required for CNN/DNN/GRU/LSTM, with no default: the `hist<h>` in the model name (also `history` in the model `.json`); the reference models `models/swatchrono_*` have CNN 100, DNN 50, GRU 100, LSTM 50. LIN: `1`. AE: ignored. |
| `--target-offset` (`0`) | Alignment: input `X[i-h:i]`, target `X[i]` (every model trained by this repository's `main_train.py`; LIN is `X[i-1] -> X[i]`, `--history 1`). Use `1` (target `X[i+1]`) only for models trained with the original pwwl repository; LIN accepts only `0`. AE: irrelevant. |
| `--output-dir` (`outputs/adversarial_suite`) | Output directory. Use a separate one per experiment: file names are reused. |
| `--seed` (`42`) | numpy/TensorFlow seed. |
| `--prediction-batch-size` (`4096`) | Batch size for model evaluation and the CorrShift queries (`corrshift`, `corrshift_feva`). |

## Target selection

| Flag | Description |
|---|---|
| `--selection` (`all`) | `all` / `attack` / `normal`, from the test labels. Mutually exclusive with `--start`. |
| `--start` / `--end` (`None`) | Target timestep interval `[start, end)` (both or neither). |
| `--max-targets` (`2048`) | Maximum number of targets; `<=0` disables the limit. |
| `--target-sampling` (`first`) | How `--max-targets` cuts a larger selection. `first`: the first N selected timesteps (with `--selection attack`, only the earliest attacks). `segments`: one contiguous block from the middle of every contiguous run of selected timesteps (with `--selection attack`, every attack); runs shorter than their share are taken whole and the rest of the budget goes to the longer runs. Blocks stay contiguous, so the window detector sees realistic stretches. Use `segments` when the targets must cover all attacks with a limited budget. |

## Attack configuration

| Flag | Description |
|---|---|
| `--attack` (`pgd_mse`) | `fgsm_mse` / `pgd_mse` / `pgd_topk` / `pgd_hinge` / `pgd_margin` / `pgd_cw` / `pgd_kl` / `corrshift` / `corrshift_feva`, or `all` = every attack except `corrshift_feva` (see [ATTACKS.md](ATTACKS.md)). |
| `--goal` (`evasion`) | `evasion` / `false_alarm` / `both`. `corrshift_feva` and `--eligible-protocol` support `evasion` only. |
| `--scope` (`both`) | `target` / `history` / `both` — what may be modified (sequence only; point = target). |
| `--score` (`mean_mse`) | **Optimization loss** of `fgsm_mse` / `pgd_mse` / `pgd_topk` / `corrshift`, NOT the detector; also the `score_before/after` reported in `attack_scores.csv`. `mean_mse` (aligned with the detector) / `max_mse` / `threshold_max` / `threshold_smooth` (the latter two = per-feature `any_j` rule, loss only; they need per-feature thresholds). The other attacks have their own loss (ATTACKS.md). |
| `--margin-beta` (`20.0`) | Smooth-max β for `threshold_smooth` and the margin attacks. |
| `--hinge-margin` (`0.9`) | `pgd_hinge` only: push each target's score below `margin·θ` (evasion) or above `θ/margin` (false alarm). Must be in `(0, 1]`; `1` aims at θ itself, smaller values leave a gap between the scores and θ. |

## Perturbation constraints

| Flag | Description |
|---|---|
| `--epsilon` (`0.10`) | L∞ budget in standardized units (StandardScaler), the same for every feature. |
| `--epsilon-raw-file` (`None`) | Per-feature budget in physical units (`.npy/.csv/.json`); converted via `scaler.scale_`, overrides `--epsilon`. |
| `--epsilon-range-fraction` (`None`) | Per-feature budget `ε_j = fraction × (max_j − min_j)` of the standardized benign training data: each reading may move by this fraction of its normal range. Overrides `--epsilon` and `--epsilon-raw-file`; must be positive; loads the training data. Use it to give every feature the same share of its normal range, which a single standardized ε does not; pair it with `--alpha-relative`. |
| `--protect-actuators` | Add the actuator features to the protected set (budget 0, never modified): names matching `P<digits>`, `MV<digits>`, `UV<digits>` (SWaT), `*_STATUS` (WADI pump/valve states), `STATUS_*` (BATADAL) and `... (MV)` (TEP manipulated variables), case-insensitive (`targets.actuator_indices`). Sensors, flows and WADI's continuous valve commands (`*_CO`) stay modifiable. Stops with an error if no column matches (HAI: use `--protected-cols`). Use it when the attacker can falsify sensor readings but not actuator states. |
| `--alpha` (`0.01`) | PGD step size in standardized units; also the CorrShift step when `--corrshift-step` is not given. |
| `--alpha-relative` (`None`) | PGD step per feature as a fraction `r` of that feature's budget (`step_j = r·ε_j`, e.g. `0.1` = ε/10, so every feature can reach its bound in about `1/r` steps). Overrides `--alpha`; must be positive. Use it with per-feature budgets (`--epsilon-range-fraction`, `--epsilon-raw-file`). Ignored by `fgsm_mse` (step = ε) and the CorrShift attacks (see `--corrshift-step-relative`). |
| `--iterations` (`20`) | PGD iterations (FGSM uses 1). |
| `--random-start` | Random init inside the ε-box (ignored by FGSM). Required for `--restarts > 1`. |
| `--top-k` (`5`) | `pgd_topk`: features modified per timestep/iteration. |
| `--protected-cols` (`""`) | Comma-separated feature names or 0-based indices that must NOT be modified. |
| `--clip-train-range` | Clip each feature to the standardized benign-training min/max. |

## Threshold and decision boundary

| Flag | Description |
|---|---|
| `--thresholds` (`None`) | Per-feature squared-error threshold vector (`.npy/.csv/.json`). Loss only, for `pgd_margin`/`pgd_cw`. |
| `--threshold-percentile` (`None`) | Estimate the **per-feature** thresholds from benign training errors (`0.995` or `99.5`). Loss only, not the detector. |
| `--reference-max-targets` (`10000`) | Max benign training targets used for threshold/KL estimation. |
| `--detection-window` (`1`) | Consecutive window `w` of the detector (`cached_detect`). Pass `best_window` from the model `.json` (tuned with θ by `main_train.py`). |
| `--gru-window-rule` (`same`) | Window rule for GRU models. `same`: the centered rule of every detector (`detector/gru.py` since commit f9dd48b). `legacy`: the original repository's GRU rule (`'full'` convolution plus backfill), only for a GRU whose θ and window were tuned with it (trained before f9dd48b). Ignored for other model types. See ATTACKS.md. |
| `--instance-threshold` (`None`) | **Scalar θ**: `best_theta` from the model `.json` written by `main_train.py` (preferred). Takes precedence over the percentile; if both are given, they are compared with a warning. |
| `--instance-threshold-percentile` (`None`) | Recompute θ = `quantile(val_instance_errors, p)` on `main_train.py`'s chronological validation split (`0.95` or `95`). |
| `--instance-threshold-ref` (`validation`) | `validation` (faithful to `main_train.py`) or `training` (legacy, training sample). |
| `--instance-score` (`mean_mse`) | Per-instance aggregation for the decision and for θ: `mean_mse` (repo) or `max_mse`. Also the score `pgd_hinge` optimizes. |

## Sanity check / reproducibility

| Flag | Description |
|---|---|
| `--sanity-check` | Reproduce the stored detector (`main_train.py`), print θ and the benign/attack detection rates on the whole series and on the final part of the test file (where `main_train.py` reports its metrics), then **exit**. Run before benchmarking. Requires `--instance-threshold[-percentile]`. |
| `--sanity-tolerance` (`0.05`) | Relative tolerance for the divergence warning between `--instance-threshold` and the reproduced θ. |

## CW-style attack

| Flag | Description |
|---|---|
| `--cw-confidence` (`0.0`) | Required margin beyond the per-feature threshold boundary of `pgd_cw`'s loss (not the θ detector). |
| `--cw-l2-weight` (`0.0`) | L2 regularization weight in the CW loss. |

## Residual-KL attack (experimental)

| Flag | Description |
|---|---|
| `--kl-reference` (`auto`) | `auto` estimates a benign residual profile from training; otherwise the path of a positive per-feature vector (`.npy/.csv/.json`). |
| `--kl-temperature` (`1.0`) | Softmax temperature over the residuals. |
| `--kl-score-weight` (`1.0`) | Weight of the detector-score alignment added to the KL objective. |

## CorrShift black-box attack (`corrshift`)

| Flag | Description |
|---|---|
| `--corrshift-rounds` (`1`) | Greedy correlation-guided search rounds (one accepted move per round at most; the search stops early when no candidate improves the score). |
| `--corrshift-step` (`None`) | Standardized step per round, capped at each feature's ε; defaults to `--alpha`. |
| `--corrshift-step-relative` (`None`) | Step per accepted move as a fraction `r` of each feature's ε (`step_j = r·ε_j`, with ε after `--corrshift-range-fraction` if given), the CorrShift counterpart of `--alpha-relative`. Overrides `--corrshift-step` and `--alpha`; must be positive. Use it with per-feature budgets and several rounds (e.g. `--corrshift-rounds 30 --corrshift-step-relative 0.10`). |
| `--corrshift-eligible` | Evasion only (ignored for `false_alarm`): average the score over E only and shift only the cells that feed E's scores (E rows, plus their history for sequence models), as `--eligible-protocol` does for the white-box attacks. Without it the score is averaged over all selected targets and every target row is shifted, including targets the detector already misses, where a shift can only add detections. Needs θ and only attack-labelled targets (`--selection attack`). |
| `--corrshift-top-k` (`0`) | Keep only the k strongest anchor correlations; `0` = all. |
| `--corrshift-min-abs-corr` (`0.0`) | Ignore correlations with smaller absolute value. |
| `--corrshift-range-fraction` (`None`) | Alternative budget: fraction of the benign standardized range; overrides ε for CorrShift only. |

## CorrShift as in FEVA-ICS (`corrshift_feva`)

`corrshift_feva` uses the run's budget (`--epsilon`, `--epsilon-raw-file` or
`--epsilon-range-fraction`), `--scope` and the protected features; it ignores `--score`
and the `--corrshift-*` flags.

| Flag | Description |
|---|---|
| `--feva-batch` (`60`) | Consecutive rows per batch; each batch gets its own constant shift (FEVA-ICS uses 60 on SWaT). Batches are cut inside each contiguous run of rows that may be shifted. |
| `--feva-corr-source` (`attacked`) | Correlations computed on the rows being attacked (`attacked`, as in FEVA-ICS) or on the benign training data (`train`). Use `train` for correlations that do not depend on the data under attack. |

## Saved outputs

| Flag | Description |
|---|---|
| `--save-series` (`full`) | `full`: complete adversarial series and perturbation (`x_test_adversarial_scaled.npy`, `delta_scaled.npy`); `delta`: perturbation only; `changed`: only the modified rows (original and adversarial, scaled and raw) in `changed_rows.npz`, small enough for sweeps and the input of `main_attribution.py --series`; `none`: no series. |
| `--save-raw-csv` | Also save the adversarial series in physical units as CSV. |

## Eligible-set protocol (white-box evasion)

| Flag | Description |
|---|---|
| `--eligible-protocol` | Evasion with one white-box attack (`fgsm_mse`, `pgd_mse`, `pgd_topk`, `pgd_hinge`, `pgd_margin`, `pgd_cw` or `pgd_kl`; not `corrshift`, `corrshift_feva` or `all`). Freezes E, optimizes the loss on E only, perturbs only the cells that feed E, records loss, evasions and ASR on E after every iteration (`iteration_metrics.csv`) and keeps the best-loss and best-ASR points as checkpoints. Requires `--goal evasion`, θ and only attack-labelled targets (`--selection attack`, or an interval inside an attack). Use it to measure ASR on E directly and to follow it per iteration. See [ATTACKS.md](ATTACKS.md). |
| `--restarts` (`1`) | Number of independent random starts (TensorFlow seed `--seed + restart`), with E fixed; the checkpoints are the best over all restarts. Values above 1 require `--eligible-protocol` and `--random-start`. |
| `--return-point` (`best_asr`) | Checkpoint returned and evaluated in `summary.csv` / `attack_scores.csv`: `best_asr` (most evasions on E, ties broken by the lower loss) or `best_loss` (lowest loss). The clean series is a candidate too. `best_asr` is chosen with the detector's decisions, so it assumes the attacker can query them. Both checkpoints are always saved (`best_loss_changed_rows.npz`, `best_asr_changed_rows.npz`, plus `best_*_scaled.npy` with `--save-series full`). |

## `summary.csv` columns

One row per (attack, goal):

- targets and scores: `attack`, `goal`, `targets`, `mean_score_before/after/change`
  (`--score` on the targets);
- perturbation: `linf_scaled`, `l2_scaled`, `mean_abs_delta_scaled`,
  `changed_cells/rows/features`;
- detector outcome (empty without θ): `eligible_targets`, `successful_targets`,
  `attack_success_rate`, `detection_rate_before/after`;
- IPAL metrics of the evaluated part of the test file, clean and attacked:
  `ipal_before_<m>` / `ipal_after_<m>` for `F1`, `Detected-Scenarios-Percent`,
  `Average-Time-to-Detection`, `FPA`, `eTaF1`, `Affiliation-F1` (all of them in
  `ipal_metrics.json`);
- detector provenance: `instance_threshold`, `instance_threshold_source`,
  `detection_percentile`, `detection_window`, `instance_score_kind`, `score_option` (the
  value of `--score`);
- the attack: `threat_model` (`white-box`: gradients of the model; `black-box-scores`:
  queries returning anomaly scores, `corrshift`; `black-box-decisions`: queries returning
  only alarms, `corrshift_feva`) and `optimization_objective`, the quantity it actually
  optimises: `--score` for `pgd_mse`, `fgsm_mse`, `pgd_topk` and `corrshift`, the attack's
  own objective for `pgd_margin`, `pgd_cw`, `pgd_kl`, `pgd_hinge` and `corrshift_feva`;
- the attack's own metadata: `runtime_seconds`, `query_count` (CorrShift attacks),
  `iterations_executed`, the white-box loss trace (`initial_optimization_loss`,
  `final_optimization_loss`, `best_loss`, `best_iteration`, `returned_point`),
  `corrshift_effective_epsilon` (`corrshift`), `feva_*` (`corrshift_feva`), and with
  `--eligible-protocol` also `restarts`, `best_asr`, `best_asr_iteration`,
  `best_loss_restart`, `best_asr_restart`, `eligible_protocol`, `checkpoints`.
  With `--attack all` the columns are the union over the attacks; an attack leaves the
  others' columns empty.
