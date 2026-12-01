# Attacks and detector

Reference on semantics: what each attack optimizes, how detection is decided, and the
comparison protocol. For operational usage see [README.md](README.md); for every flag see
[PARAMETERS.md](PARAMETERS.md).

## The reference detector (θ + window)

The **operative** detector — the one that decides detection and attack success — is the
paper/repo detector (`main_train.py`, `detector/*.cached_detect`), **not** the per-feature
`any_j` rule:

1. **per-instance score** = **mean** of the per-feature MSE (`errors.mean(axis=1)`,
   as in `main_train.py`); configurable via `--instance-score` (default `mean_mse`);
2. **θ** = percentile of the per-instance error on the **benign validation set**
   (`np.quantile(val_instance_errors, p)`), the chronological validation part of the
   training file used by `main_train.py` (AE: last 20% of the rows; sequence models:
   `utils.train_val_history_idx_split`);
3. **window** `w`: `w` **consecutive** timesteps above θ, replicating each model's
   `cached_detect` (see below), tuned jointly with θ by `main_train.py` and stored in the model `.json`.

Setting θ:

- `--instance-threshold <value>` — `best_theta` from the model `.json` written by `main_train.py` (**preferred**);
- `--instance-threshold-percentile <p>` — recompute θ internally on the *same* validation
  split (`--instance-threshold-ref validation`, default). With `training` it uses a sample
  of the training set (legacy, does not match `main_train.py`).

If you pass both, the two θ are compared and a divergence beyond `--sanity-tolerance`
triggers a warning.

Detection is computed on the **whole series** and only then restricted to the selected
targets, so `--selection`/`--max-targets` (which fragment the intervals) do not spuriously
reset the window counter at the borders.

### The window per model (mind GRU)

All models share one `cached_detect` rule. GRU used a different one in the original
repository; `detector/gru.py` dropped it in commit f9dd48b (3 October 2026):

| Model | Window rule (`w>1`) | Source |
|---|---|---|
| AE, CNN, DNN, GRU, LIN, LSTM | `np.convolve(det, ones(w), 'same') // w` (centered window) | each model's `cached_detect` |
| GRU with `--gru-window-rule legacy` | `'full'` + backfill `fill[idx-w:idx]=1`, then `Yhat[w-1:]` | `detector/gru.py` before f9dd48b |

The default is the centered rule for every model. Pass `--gru-window-rule legacy` only
for a GRU whose theta and window were tuned with the old rule (trained before f9dd48b);
its flagged region is wider (the `w` steps before a run, plus the run's first step).

## Optimization loss vs detector

`--score` selects **only the differentiable loss** optimized by `fgsm_mse`, `pgd_mse`,
`pgd_topk` and `corrshift`; it is **not** the detector. Detection and attack success
always go through the scalar θ+window detector.

- `mean_mse` (default): mean of the per-feature MSE — **aligned** with the detector, the
  natural loss;
- `max_mse`: maximum MSE;
- `threshold_max` / `threshold_smooth`: encode the legacy per-feature
  `any_j(error_j > threshold_j)` rule, kept **only** as a research loss (useful for
  `pgd_margin`/`pgd_cw`); they require per-feature thresholds (`--thresholds` /
  `--threshold-percentile`).

The other attacks ignore `--score`: `pgd_margin` and `pgd_cw` optimize the smooth
per-feature threshold margin, `pgd_kl` its KL objective plus `threshold_smooth` (or
`mean_mse` without per-feature thresholds), `pgd_hinge` the per-instance score
(`--instance-score`) relative to θ, and `corrshift_feva` uses only the detector's
decisions.

## Attack catalog

| Attack | Type | Optimizes | Extra flags needed | Class |
|---|---|---|---|---|
| `fgsm_mse` | white-box, 1 step | `--score` (step = ε) | — | `FgsmMse(PgdMse)` |
| `pgd_mse` | white-box iterative | `--score` | `--alpha --iterations [--random-start]` | `PgdMse` |
| `pgd_topk` | white-box sparse | `--score`, k features/timestep | `--top-k` | `PgdTopk(PgdMse)` |
| `pgd_hinge` | white-box iterative | per-target hinge on the detector score relative to θ | θ (`--instance-threshold[-percentile]`), `--hinge-margin` | `PgdHinge` |
| `pgd_margin` | white-box | smooth per-feature threshold margin | `--thresholds`/`--threshold-percentile` | `PgdMargin` |
| `pgd_cw` | white-box | CW hinge on the margin | thresholds + `--cw-confidence --cw-l2-weight` | `PgdCw` |
| `pgd_kl` | white-box (experimental) | residual KL + score | `--kl-reference auto --kl-temperature --kl-score-weight` | `PgdKl` |
| `corrshift` | **black-box** | greedy correlation-guided search | `--corrshift-rounds --corrshift-step …` | `CorrShift` |
| `corrshift_feva` | **black-box**, decisions only, evasion only | FEVA-ICS CorrShift: one constant correlation-signed shift per batch of rows | θ, `--selection attack`, `--feva-batch --feva-corr-source` | `CorrShiftFeva` |

The white-box attacks share the PGD loop in `base.WhiteBoxAttack.run`; each class only
overrides `objective` (and, where needed, `process_gradient`/`iterations`/
`use_random_start`/`step_multiplier`).

`--attack all` runs, in this order, `fgsm_mse`, `pgd_mse`, `pgd_topk`, `pgd_hinge`,
`pgd_margin`, `pgd_cw`, `pgd_kl` and `corrshift`: every registered attack except
`corrshift_feva`, which sets `in_all = False` (`ALL_ATTACKS` in
`adversarial/attacks/__init__.py` keeps only the attacks without that flag), so it runs
only with `--attack corrshift_feva`. With `all`, `pgd_margin`/`pgd_cw` are skipped
without per-feature thresholds, `pgd_hinge` without θ, and the white-box attacks when the
loaded artifact has no Keras model.

### `pgd_hinge`: threshold-aware PGD

`pgd_mse` minimizes the **mean** score over all targets, so it keeps spending budget on
targets already below θ and on targets it can never bring below it. `pgd_hinge`
optimizes the quantity the detector thresholds, per target:

```text
evasion:      loss = mean_t relu(s_t - margin * θ) / θ
false_alarm:  loss = mean_t relu(θ / margin - s_t) / θ
s_t = per-instance score (--instance-score, mean of the per-feature MSE by default)
margin = --hinge-margin, in (0, 1]
```

The loss is zero for every target already beyond the (slightly tightened) threshold, so
the gradient comes only from targets still on the wrong side; dividing by θ makes the
loss scale independent of the model. It uses the PGD loop and flags (`--alpha` /
`--alpha-relative`, `--iterations`, `--random-start`) and needs θ. The hinge acts on the
point score; the window rule is applied only in the evaluation.

### `corrshift_feva`: CorrShift as in FEVA-ICS

CorrShift as described in FEVA-ICS (Ghosh et al., CPSS '26, Section 4.2 and Algorithm 1),
adapted to the evasion protocol of this repository (`adversarial/attacks/corrshift_feva.py`).
Kept from the paper:

- the series is cut into batches of consecutive time steps (`--feva-batch`, 60 on SWaT);
- every batch gets its **own constant shift**, the same for all its rows;
- for each perturbable candidate feature `c`, the shift moves every perturbable feature
  `j` by its full budget `ε_j` in the direction `sign(corr(c, j))` (+ when the
  correlation is >= 0 or undefined, − when it is negative); `c` itself moves +;
- the detector is queried once per candidate (black-box, decisions only), and the
  candidate that leaves the fewest targets detected is kept;
- one pass over the batches, no iterations, no gradients;
- correlations from the data being attacked (`--feva-corr-source attacked`, default) or
  from benign training data (`train`).

What differs from the paper and its published notebook, and why:

1. **Budget**: `ε_j` is the run's own budget, as for PGD (with `--epsilon-range-fraction`,
   a fraction of the benign **training** range), not a fraction of the range of the
   attacked data, so CorrShift and PGD are compared at the same ε.
2. The candidate feature moves by `ε_c` once. Algorithm 1 and the notebook add it twice
   (once as candidate, once because `corr(c, c) = 1`), which breaks the paper's own L∞
   budget.
3. The best candidate is chosen **per batch**. The notebook initializes the best count
   once, before the loop over batches, so a batch whose candidates do not beat the best
   count so far receives a copy of an earlier batch's perturbed data.
4. The correlation of the actual features is used; the notebook indexes the correlation
   matrix with positions in the list of non-protected features.
5. **Success counts evasion only**: all targets are attack rows, and the objective is
   the number of targets NOT detected near the batch, so new alarms on missed targets
   count against the attacker. The paper counts every prediction that differs from the
   label, normal rows included.
6. Only the cells that feed the scores of E (the clean-detected targets) are shifted —
   E rows, plus their history for sequence models — as in the eligible-set protocol,
   not every row of the batch.
7. A batch is changed only if its best candidate strictly improves on leaving it
   unchanged (the notebook always keeps its best candidate).
8. Batches are processed in time order on the current adversarial series, so a batch
   sees the changes already accepted before it; the notebook queries every batch in
   isolation.

Each query recomputes scores only where the batch can change them and runs the window
rule on a padded slice; the tracked decisions are checked against the full detector at
the end, and the reported metrics always come from the full detector. Requirements:
`--goal evasion`, θ, only attack-labelled targets (`--selection attack`). Per-batch log:
`<attack>/<goal>/feva_batches.csv`; `query_count` = number of candidate queries.

## Goal and eligibility

```text
evasion:      eligible = detected_before_window
              success  = detected_before_window AND NOT detected_after_window
false_alarm:  eligible = NOT detected_before_window
              success  = NOT detected_before_window AND detected_after_window
attack_success_rate = successful_targets / eligible_targets
```

Use `--selection attack` for evasion (targets = attack timesteps) and `--selection normal`
for false alarm (targets = benign timesteps). Without θ (`--instance-threshold*`) the
detection/success metrics are disabled and only the score change is reported.

### Eligible-set protocol

By default the loss is averaged over **all** selected targets and every target row may
be modified, including targets the detector already misses on the clean series. The
eligible-set protocol (evasion only; `--eligible-protocol` for one white-box attack,
`--corrshift-eligible` for `corrshift`, always on for `corrshift_feva`;
`adversarial/sequence_protocol.py`, `adversarial/protocol_metrics.py`) instead:

1. freezes **E** = the selected targets detected by the θ+window detector on the clean
   series; all selected targets must be attack-labelled (`--selection attack`);
2. computes the loss on E only and perturbs only the cells that feed E's scores (E rows,
   plus their history for sequence models); `corrshift_feva` shifts only those cells but
   counts the detections of all selected targets near the batch;
3. still evaluates every selected target (detection rates, IPAL metrics);
   `attack_success_rate` is evasions on E / |E|, as in the default runs.

With `--eligible-protocol` the loss, evasions, ASR and detection rate are recorded after
every iteration and restart (`iteration_metrics.csv`), the best-loss and best-ASR points
are saved as checkpoints, and `--return-point` chooses the one evaluated in
`summary.csv`. `--restarts` repeats the optimization from independent random starts
with E fixed.

## Temporal alignment

- **AE**: point reconstruction → `--target-offset` irrelevant (input = target = `X[t]`);
- **CNN/DNN/GRU/LSTM**: `--target-offset 0` (default) is the alignment of the models
  trained here (input `X[t-h:t]`, target `X[t]`, `utils.reconstruction_errors_by_idxs`);
  `--history` = training value (the `hist<h>` of the model name). `--target-offset 1`
  (target one row later) is the original repository's alignment, for models trained
  with it;
- **LIN**: one-step, `--history 1 --target-offset 0` (`X[t-1] -> X[t]`).

## Correct comparison protocol

Keep constant: model/checkpoint, target indices, dataset/scaler, scope, per-feature ε,
protected features, domain clipping, θ + window, seed. **Vary only the attack method** (use
`--attack all` in a single invocation). `corrshift_feva` is not part of `all`, and
`--eligible-protocol` takes one attack per invocation: run those separately with the
same flags (as `slurm/swat_sweep.sbatch` does). Report both success and cost (runtime,
queries for CorrShift, L∞/L2, changed cells).
