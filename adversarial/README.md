# Adversarial attack suite (modular)

White-box and black-box adversarial attacks against the reconstruction/prediction-based
ICS anomaly detectors of
[`pwwl/ics-anomaly-detection`](https://github.com/pwwl/ics-anomaly-detection)
(ESORICS 2022 paper).

Detection and attack success **always** use the paper's scalar instance-level detector
(threshold `θ` on the **mean** per-feature MSE plus a consecutive `w`-window, as stored
by `main_train.py`), **never** the legacy per-feature `any_j` rule. See
[ATTACKS.md](ATTACKS.md) for the semantics and [PARAMETERS.md](PARAMETERS.md) for every
flag.

## Layout

```text
ics-anomaly-detection/
├── main_adversarial.py          # entrypoint — run from the ROOT
└── adversarial/                 # the package (like detector/)
    ├── base.py                  # Attack / WhiteBoxAttack (shared PGD loop)
    ├── attacks/                 # one implementation per attack + the ATTACKS registry
    │   ├── fgsm_mse.py  pgd_mse.py  pgd_topk.py
    │   ├── pgd_hinge.py         # threshold-aware PGD: per-target hinge on the detector score
    │   ├── pgd_margin.py  pgd_cw.py  pgd_kl.py  corrshift.py
    │   ├── corrshift_feva.py    # CorrShift as in FEVA-ICS (Ghosh et al., CPSS '26)
    │   └── __init__.py          # ATTACKS = {name: class}; ALL_ATTACKS = --attack all
    ├── constants.py             # model families: point (AE), sequence, one-step (LIN)
    ├── context.py               # ModelAdapter + AttackContext
    ├── io_utils.py              # model / scaler / training-data / vector loading
    ├── targets.py               # labels, target selection, modification masks
    ├── errors.py                # per-feature errors + (differentiable) detector scores
    ├── projection.py            # L-inf/domain projection + top-k gradient sparsification
    ├── detector.py              # scalar theta+window detector, threshold/KL calibration
    ├── protocol_metrics.py      # frozen eligible set E and metrics with explicit denominators
    ├── sequence_protocol.py     # --eligible-protocol: PGD on the frozen clean-detected targets E
    ├── evaluation.py            # evaluate_series, save_run, run_sanity_check
    ├── build.py                 # build_context (assembles everything from CLI args)
    └── cli.py                   # parse_args
```

## Attacks

| `--attack` | What it does |
|---|---|
| `fgsm_mse` | one full-ε gradient step on the `--score` loss |
| `pgd_mse` | projected gradient descent on `--score` |
| `pgd_topk` | `pgd_mse` changing only the k features with the largest gradient per timestep |
| `pgd_hinge` | PGD on a per-target hinge on the detector score relative to θ (needs θ) |
| `pgd_margin` | PGD on the smooth per-feature threshold margin (needs per-feature thresholds) |
| `pgd_cw` | CW-style hinge on that margin (needs per-feature thresholds) |
| `pgd_kl` | experimental: KL of the residual distribution plus the detector score |
| `corrshift` | black-box greedy correlation-guided search on `--score` |
| `corrshift_feva` | black-box CorrShift of FEVA-ICS (Ghosh et al., CPSS '26): one constant shift per batch of rows, chosen with the detector's decisions; evasion only |

`--attack all` runs every attack except `corrshift_feva` (its class sets
`in_all = False`); run that one with `--attack corrshift_feva`. Details in
[ATTACKS.md](ATTACKS.md).

## Environment

Run it **from the repository root** and use the same environment you trained the models
with (TensorFlow, scikit-learn, numpy, pandas). The package imports `data_loader` and uses
the relative paths `models/…` and `data/…`.

```bash
cd /path/to/ics-anomaly-detection
source venv/bin/activate
python -c "import tensorflow as tf; print(tf.__version__)"
```

`--dataset` accepts `BATADAL`, `SWAT`, `SWAT-CLEAN`, `WADI`, `WADI-CLEAN`, `HAI`, `TEP`,
and the test files `BATADAL-2`, `BATADAL-2-WB` (attacked with the BATADAL model and
scaler) and `TEP:<manipulation>` (TEP model and scaler). Only BATADAL is in the
repository (`data/BATADAL.tar.gz`); [`data/README.md`](../data/README.md) says how to
obtain and prepare the others.

## Mental model (read this first)

There are **two distinct objects**:

| | What it is | Controlled by |
|---|---|---|
| **Optimization loss** | the differentiable function the attack pushes | `--score` (+ attack-specific params) |
| **Operative detector** | decides detected / not-detected → success, detection rate | `--instance-threshold[-percentile]` + `--detection-window` |

An attack succeeds when it **flips the detector's decision**, not when it lowers the loss.

## The 3 steps

**0) Get θ and the window** (once per model): they are `best_theta` and `best_window` in
the model `.json` written by `main_train.py` (sequence models: also `history`):

```bash
python3 -c "import json; d = json.load(open('models/swatchrono_ae_s7/AE-SWAT-CLEAN-l5-cf3.0.json')); print(d['best_theta'], d['best_window'], d.get('history'))"
```

**1) Mandatory sanity check** (reproduces the stored detector):

```bash
python3 main_adversarial.py \
    --dataset SWAT-CLEAN --model-type AE \
    --model-path models/swatchrono_ae_s7/AE-SWAT-CLEAN-l5-cf3.0.h5 \
    --instance-threshold 0.1307833252882421 --detection-window 20 \
    --sanity-check
```

Compare the line `[window (w=…) | final split, as in training]` with `final_recall`
(attack detection), `final_fpr` (benign false positives) and `final_precision` in the
model `.json`. If they do **not** match, stop and investigate (wrong model/scaler,
different threshold/window, wrong `--history` or `--target-offset`).

**2) Attack** — anatomy of the command:

```bash
python main_adversarial.py \
  --dataset SWAT-CLEAN --model-type AE \
  --model-path models/swatchrono_ae_s7/AE-SWAT-CLEAN-l5-cf3.0.h5 \
  --attack pgd_mse --goal evasion \
  --selection attack --max-targets 2048 --seed 42 \
  --instance-threshold 0.1307833252882421 --detection-window 20 --instance-score mean_mse \
  --score mean_mse \
  --epsilon 0.10 --alpha 0.02 --iterations 30 --random-start \
  --output-dir outputs/adv/AE_pgd_evasion --save-series delta
```

**Sequence** models (CNN/DNN/GRU/LSTM) require `--history <h>` equal to the history they
were trained with: the `hist<h>` of the model name, also `history` in the model `.json`.
The reference models in `models/swatchrono_*` have CNN `hist100`, DNN `hist50`, GRU
`hist100`, LSTM `hist50`. `--history` has no default (the training defaults of
`main_train.py` do not apply). LIN takes `--history 1`; AE takes none. For example:

```bash
python3 main_adversarial.py \
    --dataset SWAT-CLEAN --model-type CNN \
    --model-path models/swatchrono_cnn_s7/CNN-SWAT-CLEAN-l3-hist100-kern3-units128.h5 \
    --history 100 \
    --instance-threshold 3.7148166485642697 --detection-window 10 \
    --sanity-check
```

`--target-offset` defaults to `0`, the alignment of `main_train.py` (`X[i-h:i] -> X[i]`);
pass `1` only for models trained with the original repository (`X[i-h:i] -> X[i+1]`).
θ and `w` are the `best_theta` / `best_window` stored in the model `.json` by
`main_train.py` (`legacy/main_eval.py` still uses the original shuffled split and does
not reproduce them).

## Full benchmark + aggregation

One invocation per (model, goal) with `--attack all` → all attacks share identical
targets / θ+window / budget (only the method varies). Evasion on attack timesteps, false
alarm on normal timesteps.

The examples use a BATADAL autoencoder, which is not in the repository; neither is its
scaler `models/BATADAL_scaler.pkl`. Create both first, from the repository root:

```bash
cd data && tar -xvf BATADAL.tar.gz && cd ..
python3 main_train.py AE BATADAL --ae_model_params_cf 2.0
```

With the default `--run_name results`, `main_train.py` saves the model as
`models/results/AE-BATADAL-l5-cf2.0.h5` and `.json`, and its `load_train_data` call
writes `models/BATADAL_scaler.pkl`. Take θ and the window from that `.json`
(`best_theta`, `best_window`): `--instance-threshold-percentile 0.95 --detection-window 3`
below are example values; if the `.json` differs, pass
`--instance-threshold <best_theta> --detection-window <best_window>` instead.

```bash
# EVASION
python main_adversarial.py --dataset BATADAL --model-type AE \
    --model-path models/results/AE-BATADAL-l5-cf2.0.h5 \
    --attack all --goal evasion --selection attack --max-targets 2048 --seed 42 \
    --instance-threshold-percentile 0.95 --detection-window 3 --instance-score mean_mse \
    --score mean_mse --threshold-percentile 0.995 \
    --epsilon 0.10 --alpha 0.02 --iterations 30 --random-start --top-k 5 \
    --cw-confidence 0.0 --kl-reference auto --corrshift-rounds 3 --corrshift-step 0.02 \
    --output-dir outputs/adv/BATADAL_AE_evasion

# FALSE ALARM
python main_adversarial.py --dataset BATADAL --model-type AE \
    --model-path models/results/AE-BATADAL-l5-cf2.0.h5 \
    --attack all --goal false_alarm --selection normal --max-targets 2048 --seed 42 \
    --instance-threshold-percentile 0.95 --detection-window 3 --instance-score mean_mse \
    --score mean_mse --threshold-percentile 0.995 \
    --epsilon 0.10 --alpha 0.02 --iterations 30 --random-start --top-k 5 \
    --kl-reference auto --corrshift-rounds 3 --corrshift-step 0.02 \
    --output-dir outputs/adv/BATADAL_AE_false_alarm
```

`--threshold-percentile 0.995` provides the **per-feature** thresholds that `pgd_margin`/
`pgd_cw` need as a loss (NOT the detector). Repeat for CNN/DNN/GRU/LSTM, adding
`--history <h>` (the `hist<h>` of the model name), and for LIN with `--history 1`.

`corrshift_feva` is not part of `--attack all`; run it separately, evasion only, with
the same targets, θ+window and budget:

```bash
python main_adversarial.py --dataset BATADAL --model-type AE \
    --model-path models/results/AE-BATADAL-l5-cf2.0.h5 \
    --attack corrshift_feva --goal evasion --selection attack --max-targets 2048 --seed 42 \
    --instance-threshold-percentile 0.95 --detection-window 3 --instance-score mean_mse \
    --epsilon 0.10 --feva-batch 60 \
    --output-dir outputs/adv/BATADAL_AE_corrshift_feva
```

Each run writes a `summary.csv`; merge them into an `attack × model × goal` table:

```python
import glob, os, pandas as pd
rows = []
for f in glob.glob("outputs/adv/*/summary.csv"):
    df = pd.read_csv(f); df["run"] = os.path.basename(os.path.dirname(f)); rows.append(df)
table = pd.concat(rows, ignore_index=True)
cols = ["run","attack","goal","attack_success_rate","detection_rate_before",
        "detection_rate_after","linf_scaled","l2_scaled","changed_cells","runtime_seconds",
        "instance_threshold","detection_window","instance_score_kind"]
table = table[[c for c in cols if c in table.columns]]
table.to_csv("outputs/adv/master_table.csv", index=False)
print(table.to_string(index=False))
```

## Outputs

Under `--output-dir/`:

- `summary.csv` — one row per (attack, goal): `attack_success_rate`,
  `detection_rate_before/after`, `linf_scaled`, `l2_scaled`, `changed_cells`, detector
  provenance (`instance_threshold`, `detection_window`, `detection_percentile`,
  `instance_score_kind`, `score_option`), the attack's `threat_model` and
  `optimization_objective` (what it actually optimises), `runtime_seconds`, `query_count`
  (CorrShift attacks); [PARAMETERS.md](PARAMETERS.md) lists every column;
- `target_indices.npy`, and when used `thresholds_used.npy`, `kl_reference_used.npy`,
  `x_test_original_scaled.npy` (`--save-series full`), `x_test_original_raw.csv`
  (`--save-raw-csv`);
- `<attack>/<goal>/attack_scores.csv` — one row per target (`score_before/after` on the
  `--score` loss, `detected_before/after_point`, `detected_before/after_window`,
  `eligible`, `attack_success`);
- `<attack>/<goal>/feature_errors_before/after.npy`, `target_indices.npy`,
  `attack_config.json` (every flag, ε, detector provenance and the summary row), and
  depending on `--save-series`: `delta_scaled.npy` (`full`, `delta`),
  `x_test_adversarial_scaled.npy` (`full`), `changed_rows.npz` (`changed`); with
  `--save-raw-csv` also `x_test_adversarial_raw.csv`.
- `<attack>/<goal>/ipal_metrics.json` — every IPAL metric (`evaluation/README.md`) of the
  evaluated part of the test file (`splits.evaluation_part`: the final part, not used to
  choose θ and window; the whole file for TEP, `TEP:<manipulation>`, BATADAL-2 and
  BATADAL-2-WB; the `part` key says which), clean (`before`) and attacked (`after`)
  series: attacks detected, time to detection, separate false alarms, eTaPR,
  affiliation, ...; the headline ones are also columns of `summary.csv`
  (`ipal_before_F1`, `ipal_after_Detected-Scenarios-Percent`, ...). Attack numbers are
  the documented ones (`attack_table.py`).
- `--save-series changed` writes `changed_rows.npz`, which `main_attribution.py --series`
  explains (attribution under attack).
- `--eligible-protocol` adds, in `<attack>/<goal>/`: `iteration_metrics.csv` (loss,
  evasions, ASR, detection rate per restart and iteration), `checkpoint_metrics.json`,
  the checkpoints `best_loss_changed_rows.npz` and `best_asr_changed_rows.npz` (plus
  `best_loss_scaled.npy` / `best_asr_scaled.npy` with `--save-series full`),
  `eligible_indices.npy`, `eligible_mask.npy`, `attack_row_mask.npy`,
  `evaluation_target_indices.npy`. Use a separate `--output-dir` per experiment: the
  file names are reused.
- `corrshift_feva` adds `<attack>/<goal>/feva_batches.csv`: one row per batch (rows
  shifted, targets in reach, detected targets unchanged and with the best candidate,
  best feature, accepted).

## Extending: add an attack

1. create `adversarial/attacks/my_attack.py`;
2. subclass `WhiteBoxAttack` (define `objective`, and optionally
   `process_gradient`/`iterations`/`use_random_start`/`step_multiplier`) or `Attack`
   (for black-box, define `run`); set `name` and the class flags
   (`requires_thresholds`, `requires_gradients`, `requires_train_data`; `in_all = False`
   keeps it out of `--attack all`);
3. register it in `adversarial/attacks/__init__.py`.

No `if/elif` dispatch to touch anywhere else.
