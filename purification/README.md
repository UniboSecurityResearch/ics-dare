# Diffusion-based adversarial purification for time series

DiffPure (Nie et al., ICML 2022) adapted to the reconstruction/forecasting ICS
detectors of this repository, and evaluated as recommended by Lee & Kim (ICCV 2023,
*Robust Evaluation of Diffusion-Based Adversarial Purification*).

## What the defense does

A diffusion model is trained on **benign** training data only
(`main_train_diffusion.py`). At test time, before a detector scores timestep `t`,
the window of `Lw` consecutive rows containing every row the detector uses is
**purified**:

1. **forward diffusion** to timestep `t*`: `x_t* = sqrt(ab_t*) x + sqrt(1 - ab_t*) z`
   (DiffPure Eq. 3; DDPM linear schedule, T = 1000, the discretisation of DiffPure's
   VP-SDE, so DiffPure's `t* = 0.1` is `t* = 100` here);
2. **reverse denoising** from `t*` to 0 with `K` respaced ancestral DDPM steps (the
   "number of denoising steps" of Lee & Kim; `K = t*` is the full DDPM chain);
3. the **unchanged detector** scores the purified window: AE on the scored row,
   sequence models on the `h` rows before it and on the scored row as observed
   target. The observed target is purified too, so no path from the input to the
   score bypasses the purifier (default). Phase 3 also tests the **raw observation**
   (`calibrate --observed raw`): the input is purified, the prediction is compared
   with the target row as observed, so the purifier no longer removes the anomaly
   from the score; the observed row then reaches the score unpurified, and the
   attacks differentiate that path too.

The window is `X[t+d-Lw+1 .. t+d]` with `Lw = 128` (`--context`, default 128, the length
the diffusion model is trained on; a minimum, longer if the detector needs more rows) and
a **look-ahead** of `d` rows. With `d = 0` (a
causal purifier) the scored row is the last row of the window, where the denoiser has
no right-hand context: on SWAT-CLEAN validation rows its reconstruction error there
is about 2.0-2.5 times the error inside the window, and one to three rows of
context remove almost all the gap. `d` is therefore chosen by a fixed rule on benign
validation rows (`check_denoiser.py`: the smallest `d <= 8` within 20% of the best
reachable error in every noise band; `d = 2` for `models/diffusion_swat_v1`, the model
of phases 1_v2, 2 and 3, in `outputs/purification/phase1_v2/denoiser_check/check.json`).
The look-ahead is an option of `calibrate`, `--lookahead`, and it **defaults to `0`**
(the causal purifier): the chosen `d` is used only when the report of `check_denoiser.py`
is passed (`--lookahead <check.json>`; its `chosen_lookahead` is read, and a report whose
check failed is refused) or `d` is given as an integer. The launchers pass the phase-1
report to every calibration except the causal comparisons (`--lookahead 0`). The `d` of a
defense is recorded in its `defense_*.json`, which `attack`, `per-attack` and `evaluate` read.
On SWaT (1 row per second) this delays every decision by `d` seconds; the
repository's own decision rule already uses scores up to `w // 2` steps ahead
(centered window). The causal purifier is calibrated as well, for comparison.
With `t* = 0` the purifier is the identity and the defended detector *is* the
original detector, for any `d` (checked).

Because purification changes the error distribution, the defended detector gets its
own threshold `theta` and window `w`, chosen by **exactly** `main_train.py`'s
procedure (validation part of the training file, grid search on the tuning part of
the test file with the same metric and FPR cap), and is reported on the final part.
Every draw on the final part is also scored with the IPAL metrics (`evaluation/`):
`final_draws_ipal` in the calibration record, and the share of attacks detected, the
time to detection, the separate false alarms and eTaF1 in `summary.csv`
(`final_scenarios`, `final_ttd`, `final_fpa`, `final_etaf1`): a defense that keeps the
row-level F1 but misses whole attacks shows up there.
The purification commands score the final part of the test file only (`attack` by default;
`attack --split tune` attacks the tuning part, as phase 1 does), so they are meant
for SWaT, WADI, BATADAL and HAI: in the TEP files the only attack is in the tuning part.
The concealment attacks with the attacker in the attacked stages (`--controlled stage-all`,
the default, or `stage-sensors`) need the SWaT attack table (the stages of each attack's
targets); on the other datasets `conceal` and `evaluate --whitebox` need `--controlled all`
or `all-sensors`.

## From a fresh checkout

The repository holds the code and the 18 reference detectors with their scaler
(`models/swatchrono_<arch>_s<seed>`, `models/SWAT-CLEAN_scaler.pkl`, see
`models/README.md`); not the data (SWaT: `data/README.md`), not the diffusion model or
the other purifier models, and no output (`outputs/` is not tracked). The detectors to
defend are the reference detectors: the seed-7 ones `models/swatchrono_<arch>_s7`
(`<arch>` = `ae`, `cnn`, `dnn`, `gru`, `lstm`, `lin`) in phase 3 and below, all 18 in
phase 2. The `.json` of each holds the stored threshold and
window (`best_theta`, `best_window`, with `threshold_percentile` and `final_f1`), which
`calibrate` must reproduce at level 0 and re-chooses for the defended detector at every
other level (`--operating-point stored` keeps them instead). The commands, in order, from
the repository root, for AE seed 7 (the other detectors the same way, with their
`--model-dir`); training and calibration are meant for a GPU (the cluster jobs use one,
`slurm/purification.sbatch`):

```sh
# 1. diffusion model, benign SWAT-CLEAN training rows only (defaults: 128-row windows,
#    100 000 steps, batch 128); --out is a new folder (weights.npz, config.json,
#    train_log.csv); exit 4 if the model has not learnt structure
python3 main_train_diffusion.py SWAT-CLEAN --out models/diffusion_swat

# 2. check it on benign validation rows and choose the look-ahead d; --out is the report
#    FILE (JSON, must not exist; its folder is created); exit 4 if the check fails
python3 -m purification.check_denoiser --diffusion models/diffusion_swat \
    --out outputs/purification/denoiser_check/check.json

# 3. calibrate the defended detector (DiffPure, K = 10, look-ahead from step 2); per t*:
#    tstar<t*>_k<K>_ddpm.json (record) and defense_tstar<t*>_k<K>_ddpm.json, plus summary.csv;
#    exit 3 if t* = 0 does not reproduce the stored theta, window and F1
CAL=outputs/purification/ae_s7/calib
python3 main_purification.py calibrate --dataset SWAT-CLEAN --model-dir models/swatchrono_ae_s7 \
    --diffusion models/diffusion_swat --lookahead outputs/purification/denoiser_check/check.json \
    --t-star 0 20 50 --steps 10 --out $CAL

# 4. PGD + EOT against the defense at t* = 50 (the undefended reference: the same command
#    with defense_tstar0000_k000_ddpm.json): budget 5% of each feature's training range,
#    actuators protected, one block of 64 rows from the middle of every attack of the final
#    part; --model-dir, --defense, --goal and --out are required
python3 main_purification.py attack --dataset SWAT-CLEAN --model-dir models/swatchrono_ae_s7 \
    --defense $CAL/defense_tstar0050_k010_ddpm.json --require-reproduction $CAL/tstar0000_k000_ddpm.json \
    --goal evasion --epsilon-range-fraction 0.05 --protect-actuators --block-length 64 \
    --out outputs/purification/ae_s7/attack/t50_evasion

# 5. black-box concealment of the attacks of the final part (no detector involved):
#    concealed.npz and concealed.json in each --out
python3 main_purification.py conceal --dataset SWAT-CLEAN --attack replay --controlled stage-all \
    --out outputs/purification/conceal/replay_stage-all
python3 main_purification.py conceal --dataset SWAT-CLEAN --attack autoencoder --controlled stage-all \
    --out outputs/purification/conceal/autoencoder_stage-all

# 6. the defense without attack, after the two concealments and after the white-box
#    concealment against the undefended and the defended detector; --full-final adds the
#    IPAL metrics on every row of the final part (ipal_* in summary.json); per_run.csv
python3 main_purification.py evaluate --dataset SWAT-CLEAN --model-dir models/swatchrono_ae_s7 \
    --defense $CAL/defense_tstar0050_k010_ddpm.json --require-reproduction $CAL/tstar0000_k000_ddpm.json \
    --concealed outputs/purification/conceal/replay_stage-all/concealed.npz \
        outputs/purification/conceal/autoencoder_stage-all/concealed.npz \
    --whitebox undefended defended --full-final --out outputs/purification/ae_s7/eval/t50

# tables of everything under a folder
python3 -m tools.purification_report outputs/purification/ae_s7
```

File names: a DiffPure defense is `tstar<t*>_k<K>_<sampler>` with `K = min(--steps, t*)`
(`k000` at `t* = 0`), another purifier `<kind>_l<level>`; the suffixes `_keepact`,
`_rawobs`, `_oppct` and `_opstored` mark `--keep-actuators`, `--observed raw` and
`--operating-point percentile` / `stored`. `attack`, `per-attack` and `evaluate` take the
purifier (diffusion model, `t*`, K, sampler), the window geometry (context, look-ahead)
and the defended theta and window from the `--defense` file, so their `--diffusion`,
`--steps`, `--sampler`, `--context`, `--lookahead` and `--target-offset` options are not
used (a warning says so if one is given); `--model-dir` must be the detector the defense was calibrated for. The training
scripts, `check_denoiser`, `attack`, `per-attack`, `conceal`, `evaluate` and
`calibrate` refuse to overwrite a finished output (a second run needs a new `--out`;
`calibrate --overwrite` recomputes one); a run that was interrupted before its last file
is simply run again, which is what a resubmitted Slurm array does.

**Files the later sections and the launchers expect.** The sections below and the
launchers `slurm/purification_phase*.sh` and `slurm/purification_followup.sh` use fixed
paths that are not in the repository:

| path | produced by | used by |
|---|---|---|
| `models/diffusion_swat_v1` | `python3 main_train_diffusion.py SWAT-CLEAN --out models/diffusion_swat_v1` (the defaults are the settings of the first phase-1 run) | phases 1, 2, 2f and 3 (1, 2 and 3 refuse to queue without its `weights.npz`) |
| `outputs/purification/phase1_v2/denoiser_check/check.json` | `python3 -m purification.check_denoiser --diffusion models/diffusion_swat_v1 --out outputs/purification/phase1_v2/denoiser_check/check.json`: the first job of phase 1 (with `--expect-data`, the digests of the SWaT files) | `--lookahead` of the calibrations of phases 1, 2, 2f and 3 (2, 2f and 3 refuse to queue without it; phase 2 also accepts `LOOKAHEAD=<integer>`) |
| `models/purifier_magnet_swat_v1`, `models/purifier_defensegan_swat_v1` | `python3 main_train_purifier.py SWAT-CLEAN --kind magnet --out models/purifier_magnet_swat_v1`, the same with `--kind defensegan --out models/purifier_defensegan_swat_v1` | phase 3 (its first array trains them when their `config.json` is missing) |

Phase 1b reuses the phase-1_v2 calibrations, phases 2m and 2f the phase-2 ones, so they
run after those phases in the same repository. A retrained diffusion model is a new
model: the `d = 2` and the results below refer to `models/diffusion_swat_v1`.

## How it is attacked (Lee & Kim's recommendation)

`main_purification.py attack` (implementation in `attack.py`):

* **PGD + EOT**, not AutoAttack (Lee & Kim, Table 2); EOT averages the gradient over
  independent purification draws;
* gradients by **direct back-propagation through the whole defense**: forward noise
  (reparameterisation), every denoising step, the detector -- *not* the adjoint
  method (Lee & Kim, Table 1); a **surrogate** process (fewer steps, same `t*`) as an
  alternative attacker; **BPDA** and a **defense-blind** attacker as weaker
  references;
* the same budget and mask conventions as the undefended benchmark
  (`slurm/swat_sweep.sbatch`): L-inf box of a fraction of each feature's training range
  (`--epsilon-range-fraction`, default 0.10), actuators protected (`--protect-actuators`,
  off by default, passed by the launchers except in the actuators-free checks), sign
  steps of `alpha_relative x eps` (`--alpha-relative`, default 0.10), random start
  (`--no-random-start` starts from the clean series); evasion
  loss on the targets the (defended) detector flags on clean data (E), false-alarm
  loss on normal targets;
* **one threat model for every arm** (`--modifiable detector`, default): the attacker
  may change the rows that feed the UNDEFENDED detector at the loss targets (target
  row, plus history rows for sequence models), whether or not a purifier is present;
  the purifier also reads unmodified context rows. `--modifiable window` lets the
  attacker change the whole purified windows (a stronger attacker that also controls
  the context the defense adds); in the first phase-1_v2 attacks this was the only
  option, which gave the defended arms far more modifiable rows than the undefended
  one -- those results are kept as that stronger-attacker reference;
* the stochastic defense is evaluated with **fresh randomness** over several draws
  (`--eval-draws`, default 10; mean +- std); the undefended reference (`t* = 0`) uses the
  same code.

## Files

| file | content |
|---|---|
| `schedule.py` | DDPM schedule, forward noising, respaced DDPM / DDIM reverse chain |
| `denoiser.py` | 1-D U-Net noise predictor (plain TF, weights in `.npz`) |
| `purifier.py` | `Purifier` (full / BPDA gradients, stateless seeds) |
| `instances.py` | instance windows (context, look-ahead) and errors of the defended detector |
| `check_denoiser.py` | quality gate of the noise predictor, error profile, look-ahead rule |
| `calibration.py` | replica of `main_train.hyperparameter_search` + reproduction check |
| `attack.py` | PGD + EOT runner, evaluation over draws |
| `common.py` | loading helpers shared by the entrypoints (detector, data with the saved scaler, purifiers, threshold grids, data digests); nothing is ever written to `models/` or to the scaler file |
| `check_tasks.py` | check of the task files of `slurm/purification.sbatch` before queueing: each line parsed by its script's own argument parser (`main_purification.py` or `main_train_purifier.py`), `--out` equal to the task folder, no folder used twice |
| `tests/` | analytic tests of the processes (DiffPure App. B.5) and gradient checks |
| `../main_train_diffusion.py` | training of the noise predictor |
| `../main_purification.py` | entrypoint, five sub-commands: `calibrate`, `attack`, `per-attack`, `conceal`, `evaluate` |
| `../tools/purification_report.py` | tables from the outputs |
| `../tools/purification_per_target.py` | per-target analysis of an attack folder (`per_target.json`), bootstrap intervals over blocks |
| `per_attack.py` | detection of whole attacks without an attacker (`per-attack`) |
| `purifiers.py` | the other purification methods (smooth, quantize, score, bounded, magnet, defensegan, stageimpute) |
| `window_models.py` | window autoencoder / VAE for MagNet and Defense-GAN (plain TF, weights in `.npz`) |
| `concealment_eval.py` | the concealment attacks of Erba et al. (black-box replay and autoencoder; white-box, DIMVA 2023) against a defense, and its evaluation (`conceal`, `evaluate`) |
| `../main_train_purifier.py` | training of the MagNet / Defense-GAN window models |
| `../slurm/purification.sbatch` | generic cluster worker (one task line per array element) |
| `../slurm/purification_phase*.sh`, `../slurm/purification_followup.sh` | launchers of each phase: no argument = queue, `--report` = tables and archive, `--plan` = write and count the tasks without queueing (phases 2, 2m, 2f and 3; phases 1 and 1b have no `--plan`) |
| `../tools/purification_analysis/` | read-only Perl analysis of the phase-2 records (p-values, per-block matrix, theta-alone control, follow-up tables; Perl core modules only; usage in each header) |

## Checks built into the code

* `python -m purification.tests.test_schedule`: with the exact noise predictor of
  Gaussian data the chain reproduces its closed-form mean, variance and derivative
  (Monte Carlo), and approximates the true posterior (mean and derivative within 1%;
  DDPM's fixed per-step variance underestimates the posterior variance, as expected);
* `python -m purification.tests.test_defended`: identity defense = attack suite's
  errors and gradients exactly; gradient through the purifier = finite differences;
  BPDA backward = identity;
* `python -m purification.tests.test_attack_smoke`: every attack arm end to end on
  synthetic data (toy AE and denoiser);
* `python -m purification.tests.test_variants`: the variants (raw observation:
  errors, scorer and gradients; fixed operating point; `calibrate` end to end, then
  attacks and per-attack detection of a raw-observation defense; `calibrate` with the
  other purifiers writes the names the phase-3 launcher expects);
* `python -m purification.tests.test_purifiers`: every purifier (identity at level 0,
  kept channels, seeds, gradients against finite differences, BPDA) and a short training
  of the MagNet / Defense-GAN models;
* `python -m purification.tests.test_concealment_eval`: the concealment attacks (only attack rows,
  only controlled features, valid states, normal range, causality of the white box) and
  the `evaluate` command end to end;
* `calibrate` exits with code 3 if level 0 (`t* = 0`) does not reproduce the stored
  percentile, window, theta and final F1 (tolerances under "Reproduction check" below);
  `attack` and `evaluate` with `--require-reproduction <t* = 0 record>` refuse to run
  (exit 3) unless that record reproduced the stored detector;
* `attack` checks that the fast (neighbourhood-only) detection equals the full
  detector on the undefended series and that every perturbation is within budget;
* `main_train_diffusion.py` exits with code 4 if the model has not learnt structure
  (validation loss on t <= 300 not below half the structure-free predictor's);
* `check_denoiser.py` (the first job of phase 1; phases 2, 2f and 3 read its report)
  re-checks the model on validation rows, reports the error profile along the window and
  chooses the look-ahead; it writes the report to the file given by `--out` (JSON, must
  not exist: `outputs/purification/phase1_v2/denoiser_check/check.json` in phase 1) and
  exits with code 4 if the check fails.

History: the first phase-1 run (jobs 59934-59936) trained `models/diffusion_swat_v1`
(100k steps, validation loss 2% of the structure-free predictor's) but stopped at a
second criterion that compared the mean loss over 64-row and 128-row windows (limit
1.25, measured 1.31). That ratio measures the share of edge rows in a window, not the
network (the interior loss is the same at every length), so the criterion was removed;
investigating it revealed the right-edge effect that the look-ahead addresses. The
trained model is reused unchanged.

## Selection rule for phase 2 (fixed before phase 1 runs)

All on the **tuning** split, AE seed 7:

1. *utility*: keep the `t*` whose defended tuning F1 is at least the undefended
   tuning F1 minus 0.05 (absolute);
2. *robustness*: among them, the `t*` with the highest worst-case detection rate over
   all attack targets (see the note on E below) under evasion at budget 0.05 (worst case over the full-gradient, surrogate, BPDA
   and blind attackers that were run at that `t*`, otherwise over the full-gradient
   one); ties (within 1 percentage point) go to the smaller `t*`; false-alarm
   robustness is the tie-break after that;
3. *attack strength*: EOT = the smallest value of {1, 5, 10, 20, 40} whose detection
   rate on E is within 1 percentage point of EOT 40; iterations = 200 unless the
   500-iteration run is more than 1 point stronger (then 500);
4. *denoising steps / sampler*: K = 10 DDPM unless K = 5, K = 20 or DDIM is more
   robust by more than 1 point at the same `t*` without violating 1.

If no `t*` > 0 satisfies 1, the result is that the defense costs too much clean
detection on SWaT for this detector, and phase 2 reports that rather than a tuned
defense.

## Phases and their launchers

All launchers are in `slurm/` and are run from the login node, e.g.
`bash slurm/purification_phase3.sh --plan`. They need the files listed under "Files the
later sections and the launchers expect" above.

1. `purification_phase1.sh` (AE seed 7, **tuning** split, 512 targets per attack):
   denoiser check, clean-utility curve over `t*` (with and without look-ahead),
   adaptive attacks over `t*` at budgets 0.02 / 0.05 / 0.10, attack-strength checks
   (EOT and iteration saturation, surrogate, BPDA, blind, huge budget) and defense
   variants (K, DDIM), queued in order of priority. The configuration for phase 2 is
   chosen here.
1b. `purification_phase1b.sh`: the phase-1_v2 attacks redone with one threat model
   for every arm, the whole-range sanity check redone from the clean series with
   small steps (with steps of 10% of the range and a random start over the whole
   range, sign-PGD failed even on the undefended detector: 0% evasion; from the clean
   series with 1% steps: 96% on the development AE), and two more step sizes.
2. `purification_phase2.sh` (all 18 detectors, **final** split, one block of 64 rows from
   the middle of every attack and of every normal stretch (`--block-length 64`, see
   "Target geometry" below), the phase-1b threat model; the values chosen in phase 1b
   are required environment variables: `T_STARS`, `STEPS`, `EOT`, `ITERS`, `ALPHA`,
   `MODIFIABLE`): a short diagnostic on the tuning split (`p0`,
   per-target records), the calibrations (also a noise-only ablation and the causal
   purifier for AE seed 7), then one attack array in order of priority: P1 main
   budget for every detector; P2 attack strength on seed 7 (surrogate, BPDA, blind,
   EOT 1, log-score loss, 3 restarts); P3 mechanism and ablations (actuators free,
   stronger attacker, noise only, causal, whole range); P4 the `t*` curve; P5 step
   0.025 x 500 it.; P6 blocks of 128 rows (`BIG_BLOCK`); P7 the other budgets. The attack
   array is queued on hold until `p0` has been checked. `--plan` writes and counts the tasks
   without queueing. Every attack refuses to run (exit 3) if its detector's `t* = 0`
   calibration did not reproduce the stored detector (`--require-reproduction`).
2m. `purification_phase2_margin.sh`: the false-alarm attacks redone with `--loss
   margin`, because the phase-2 strength check found the standard false-alarm attack
   not saturated under purification (log loss up to +14 points on seed 7). M1 margin
   (kappa 0.5) for all 18 detectors at `t*` = 0 and T_STARS; M2 log loss for seeds 21
   and 42 (so the worst case over mean, log and margin exists for every detector); M3
   kappa 0.1 on seed 7 (sensitivity). Same calibrations and output tree as phase 2.
2f. `purification_followup.sh`: five checks from the per-attack analysis of the phase-2
   records, on the same calibrations and output tree. F1: a higher theta alone, no
   purifier (`--theta-factor`), because raising theta reproduced most of the false-alarm
   gain when the phase-2 scores were re-thresholded offline. F2: false alarm by an attacker
   who also changes the context rows (`--modifiable window`) on the other 17 detectors,
   because on AE seed 7 this removes the gain. F3: sensors-only purifier (`calibrate
   --keep-actuators`), because the attacks on actuators account for most of the evasion
   loss; the actuator channels are treated as known during the denoising, so this assumes
   the attacker cannot spoof them. F4: budget on the range without the plant's start-up
   (`--range-start 21600`), which sets the range of many sensors. F5: detection of whole
   attacks without an attacker (`main_purification.py per-attack`), because row-level F1
   is dominated by attack 28 and the attacks are otherwise measured on a central block.
   Queued in the order calibrations of F3 -> F3 and F4 -> F5, F1, F2.
3. `purification_phase3.sh` (November 2026): purification against the **realistic
   concealment attacks of Erba et al.**, which the gradient attacks of phases 1-2 are not:
   those change past readings too and optimise a whole block as if the future were known,
   which Erba et al. (RICSS 2024) show is not realisable ("the attacker knows the future
   and alters the past"); they remain a worst case. Here the attacker rewrites, in real
   time, only the current readings of the PLCs it controls (the stages of the attacked
   components), with no magnitude budget (any value in the normal range):
   * black box (`main_purification.py conceal`): replay of normal readings recorded
     before the attack (as many rows as the attack lasts, 200 rows away from any attack:
     `--capture`, `--guard`), and an autoencoder trained on benign data that maps anomalous
     readings to normal-looking ones (the `concealment/` suite), stage-all and
     stage-sensors;
   * white box (`main_purification.py evaluate --whitebox`): Erba & Tippenhauer, DIMVA 2023,
     reading by reading, continuous readings of the current row only, against the
     undefended detector (the attacker does not know the purifier) and the defended one
     (it does, EOT over the purifier's randomness).
   Purifiers (`calibrate --purifier`, purification/purifiers.py): DiffPure, smoothing and
   quantisation (Guo et al. 2018), score-based Langevin purification (Yoon et al. 2021),
   PixelDefend-style bounded likelihood ascent (Song et al. 2018), MagNet's reformer
   (Meng & Chen 2017) and Defense-GAN's projection (Samangouei et al. 2018; generator =
   a VAE decoder), the last two trained by `main_train_purifier.py`. Each in four
   variants: plain; A (`--observed raw`); B (`--keep-actuators`); A + B. And
   **leave-one-stage-out imputation** (`stageimpute`, variants A and A + B only; see
   below). Seed 7, all six
   architectures; block rows flagged and attacks detected without attack and after each
   attack (`table_concealment.csv` of the report). `evaluate --full-final` also decides
   on every row of the final part (as costly as one calibration per series and draw) and
   adds the IPAL metrics of each series (`ipal_*` in `summary.json` and in the report);
   the launcher does not pass it. The evaluations go to `outputs/purification/phase3/<run>/eval/`;
   the command was called `erba` before (output folders `<run>/erba/`, module
   `purification/erba.py`, now `concealment_eval.py`), and the launcher stops if it finds
   an old `<run>/erba/` folder, which is to be renamed `<run>/eval/`.

### Leave-one-stage-out imputation (`--purifier stageimpute`)

Phase 2 showed why denoising fails here: a model of normal data moves every window
towards normal, so it removes the real attack with the perturbation, and it works in the
direction of an attacker who wants an attack to look normal. The attacker of Erba et al.
controls the PLCs of the attacked stage only: it can make ITS readings look normal, not
make them agree with what the other stages measure. `StageImputePurifier` therefore does
not denoise a stage's readings; it discards them and regenerates them from the other
stages (one reverse diffusion per stage, the stage's channels from noise at timestep
`level`, the others known by replacement after every step; `resample` = RePaint's
resampling, `samples` = imputations averaged), and the detector compares the result with
the readings as observed (`--observed raw`, mandatory). With `level` = 1000 the observed
readings of a stage have no path to their own imputed values (checked by the test: the
gradient is exactly zero), so the attacker reaches the score only through the observed
side and through the conditioning of the OTHER stages. It uses the diffusion model of
phase 1 (no training). Groups: the stage in the tag (SWaT, WADI) or a JSON file
(`--purifier-opt groups=FILE`).

    python3 main_purification.py calibrate --dataset SWAT-CLEAN --model-dir models/swatchrono_ae_s7 \
        --purifier stageimpute --diffusion models/diffusion_swat_v1 --levels 0 1000 \
        --purifier-opt steps=20 resample=2 --observed raw --lookahead <check.json> --out <folder>

What it can and cannot show. It can expose a concealment that breaks the agreement
between stages (a replayed stage out of phase with the others; a spoofed level while
the downstream flow changes). It cannot expose an attack whose physical effect stays
inside the stages the attacker controls, nor an attacker who controls every stage
(`--controlled all`): there the data carry no evidence. Cost: stages x steps x resample
x samples denoiser evaluations per window (6 x 20 x 2 = 240 on SWaT, against 10 for
DiffPure with K = 10); `--context 32` or 64 reduces the window if the calibration of the
whole test file is too slow. On the synthetic test (two correlated stages, exact
noise predictor) plain replacement recovers a correlation of 0.77 with the other stage
against 0.90 exact, `resample=4` 0.91: resampling matters.

Tools added for phase 2: `--loss log` (PGD on the mean log score, so targets far
above `theta` do not dominate the objective), `--loss margin --margin kappa` (the log
score relative to `theta`, capped once a target is past `theta` by kappa: the decision
counts targets past `theta`, not how far past, and with the mean objective PGD raised
the mean score by inflating a few windows while the share flagged stayed flat), `--sampler noise` (ablation: the
forward noise of `t*` rescaled to the input, no denoiser), `per_target.json` in every
attack folder (targets, E, per-target detection rates, scores of the scored
timesteps clean and attacked, which of them were modifiable) and
`tools/purification_per_target.py` (decision geometry, per-block results, 95% bootstrap
intervals over blocks, paired differences between arms).
Target geometry (found with the phase-2 `p0` records). A row is flagged only if all
`w` scores of its centred window exceed `theta`, so a block of `L` target rows can have
at most `L - w + 1` rows flagged in a false-alarm attack, and the evasion numbers are set
block by block: in `p0` every tuning block is flagged entirely or not at all, and the
undefended attack at budget 0.05 removes exactly one block (attack 7, LIT301) of 14. The
phase-1 sampling (512 rows spread over the runs) gives blocks of 26-29 rows on the
final split, i.e. a false-alarm ceiling of 0.67 / 0.30 / 0.00 for `w` = 10 / 20 / 30,
which also differs between arms whose recalibrated `w` differs (phase 1b: 0.737 at
`t* = 10`, `w = 10`, against 0.443 undefended, `w = 20`, are both their ceilings). Phase
2 therefore uses `--block-length 64`: one block of 64 rows from the middle of every
attack (18 on the final split) and of every normal stretch (19); every run there is at
least 75 rows long and 64 > 30 = the largest `w`. Results are reported per row (with
each arm's ceiling) and per block (blocks with at least one row flagged), with
intervals over blocks, the independent units.

Reproduction check: percentile and window identical, final F1 within 1e-3, `theta`
within 2e-3 relative (it is a quantile of float32 GPU scores: cnn s7/s21, dnn s42 and
lstm s42 moved by 1.3e-4 to 8.5e-4 with the final F1 equal within 1.4e-4). The attack
guard recomputes the check from the calibration record, so records written with the
earlier 1e-4 tolerance are judged by the current rule.

`python3 -m purification.check_tasks TASKFILE ...` parses every task line with the argument
parser of the script it runs (`main_purification.py` or `main_train_purifier.py`) before
anything is queued (the launchers of phases 2, 2m, 2f and 3 run it when TensorFlow is
importable; they always check that `--out` equals the task folder).

### Outcome of phase 1b (AE seed 7, tuning split, 512 targets)

* All 61 attacks completed. Whole-range check from the clean series (step 0.01,
  actuators free): the undefended detector drops from 0.553 to 0.174 of the targets
  flagged (ASR 0.69): the attack machinery works (it gave 0 in phase 1_v2), though
  sign-PGD is no oracle at that budget.
* Convergence at budget 0.05: steps 0.025 (500 it.), 0.10 and 0.25 agree within
  0.3 points at `t* = 0` and 20 and within 1.1 points at `t* = 50`; EOT 1 / 20 / 40
  and 200 / 500 iterations agree within 0.7 points; full gradient ~ surrogate >
  BPDA >= blind, as expected.
* Rule 1 admits `t* <= 50`. Rule 2 (worst-case share of targets still flagged under
  evasion at budget 0.05): `t* = 0` 0.480; 5 0.408; 10 0.361; 20 0.356; 30 0.356;
  50 0.375. **No `t* > 0` improves evasion robustness: negative result.** Even
  without any attack the defended detector flags fewer targets (0.41-0.42 at
  `t* >= 20`) than the undefended one under attack. Among `t* > 0` the rule picks
  `t* = 5`. Rule 3 gives EOT 1 (within 1 point of EOT 40) and 200 iterations.
* False alarm at budget 0.05 does improve: 0.443 undefended, 0.164 at `t* = 5`,
  about 0.01 at `t* = 20-30`, 0.033 at `t* = 50`; at budget 0.10 the gain mostly
  disappears (0.441 at `t* = 20`, 0.310 at `t* = 50`, 0.737 at `t* = 10`).
* Budget-insensitive floors (`t* = 0`: 0.4805 flagged and 0.4434 false alarms at both
  0.05 and 0.10) suggest structural limits of the threat model (protected actuators;
  a false alarm needs `w` consecutive scores above `theta`, which bounds it by the
  geometry of the target blocks). Checked on the 1b targets: the share of targets
  whose window lies entirely inside the target blocks is 0.4434 (false alarm, w=20;
  0.7363 for w=10) and 0.4805 (evasion, w=20) -- exactly the undefended results.
  For false alarm this is the ceiling (blocks of ~34 rows, w consecutive rows above
  theta needed). For evasion the coincidence is not explained yet (pushing any row of
  a block below theta would also clear interior targets): phase 2 `p0` reruns these
  attacks with per-target records. Phase 2 P3 also runs with actuators free.

Evasion comparisons across `t*` use the detection rate over ALL attack targets
after the attack (`flagged`), not only over E: E is the set each detector flags on
clean data, so it differs between `t*` and DR on E is not comparable across them.
