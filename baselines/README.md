# IPAL baselines

Six detectors of the IPAL IDS framework ([ipal_ids_framework](https://github.com/ipal-ids/ipal_ids_framework),
commit `0d71866`, MIT licence, Copyright (c) 2021 FKIE-CAD, see `LICENSE-ipal_ids_framework`),
ported to the standardised series of this repository so that they can be trained,
evaluated, attacked and explained like the neural detectors of `main_train.py`.

| kind (`model_type`) | IPAL class (file)                                   | state kept by IPAL               | `history` of the port                        |
|---------------------|-----------------------------------------------------|----------------------------------|----------------------------------------------|
| `MINMAX`            | `MinMax` (`ids/simple/minmax.py`)                   | none                             | 0                                            |
| `HISTOGRAM`         | `Histogram` (`ids/simple/histogram.py`)             | sliding window of known values   | `window_size - 1 + unknown_slack` (199)      |
| `STEADYTIME`        | `SteadyTime` (`ids/simple/steadytime.py`)           | length of the current run        | `max Lmax + 1 + unknown_slack` (data)        |
| `AUTOREGRESSION`    | `Autoregression` (`ids/autoregression/Autoregression.py`) | AR lags, CUSUM from the start | `cusum_window - 1 + max order` (99 + order)  |
| `GECO`              | `GeCo` (`ids/geco/geco.py`, `equations.py`)         | previous row, CUSUM from the start | `cusum_window` (100 to 1000)               |
| `ISOLATIONFOREST`   | `IsolationForest` (`ids/classifier/IsolationForest.py`) | none                         | 0                                            |

Train one with `main_train_baseline.py` (below); the model folder it writes is read by
every command of the repository (`detector/store.py`, `--model-dir`).

Histogram and SteadyTime watch only discrete features (at most `discrete_threshold`
distinct training values: pumps, valves, switches). On a dataset without them, such as
the TEP files, they have nothing to watch and never raise an alarm (checked on
`TEP:cons_p2s_s1`); use them on SWaT, WADI, BATADAL and HAI.

## The interface (`base.py`)

```python
from baselines import BASELINES, load_baseline
model = BASELINES["MINMAX"](threshold=1.0)      # IPAL's default settings, overridable by keyword
model.fit(x_train, columns)                      # benign standardised rows (n, d)
scores = model.feature_scores(x, rows)           # (len(rows), d), float >= 0
model.save("models/run/MINMAX-SWAT")             # .json (+ .pkl for Isolation Forest)
model = load_baseline("models/run/MINMAX-SWAT")
```

* `feature_scores(x, rows)`: the score of feature j at row r is computed **only** from
  `x[r - history : r + 1]` (`history` is set by `fit`); every requested row must be
  `>= history`. A series of exactly `history + 1` rows can be scored at its last row.
  Scoring a whole series computes on rows `min(rows) - history .. max(rows)` once
  (450 000 x 51 rows: about a second per detector, table below).
* **IPAL's decision is exact: IPAL raises an alert for feature j at row r if and only if
  the score is > 1.** A row is an IPAL alarm when its largest score is > 1: instance
  score `"max"` (`max_mse` in `adversarial/errors.py`), `best_theta = 1.0`,
  `best_window = 1`. Isolation Forest decides per row: its score is repeated in every
  column. Each score is computed from IPAL's own comparison (the decision) and a graded
  ratio; where rounding makes them disagree at the border, alerts are lifted to at least
  `ALERT_FLOOR = 1 + 2**-20` and non-alerts capped at 1, so that the rule also survives
  the float32 cast of `model_errors_numpy`.
* Every input (training and scored rows) is first rounded to float32, the precision at
  which the attack, evaluation and attribution code hand series to the detectors: a series
  gives the same scores as float32 or float64. Values never seen in training are recognised
  by exact equality, as in IPAL.
* `to_dict()` / `from_dict()`: JSON-serialisable `kind`, `settings`, learnt `state`,
  `history`, `columns`; `save(prefix, extra)` writes `prefix.json` with `to_dict()` under
  `"baseline"` (the keys of `extra` at the top level), `load(prefix)` / `load_baseline`
  read it back.

The scores are not differentiable. **White-box gradient attacks, gradient attribution
(SM, SG, IG, EG, SHAP) and purification do not apply** (the CLIs refuse or skip them:
`icsdare bench` lists them as skipped). **Black-box attacks, the concealment attacks,
the evaluation (`tools/evaluate_detectors.py`, IPAL metrics) and the MSE, LEMNA and
LEMNA-FUNG attribution apply**: they only call `feature_scores`.

## The detectors

Descriptions in quotes are IPAL's `_description`. Settings marked *port* do not exist in
IPAL. "Unknown value": a value of a discrete feature never seen in training.

### MINMAX

"The MinMax detects whether a sensor's/actuator's current value exceeds the range
observed in the training data and raises an alarm if any observation falls outside that
range. This approach is motivated by the intuition that process values of industrial
systems relate to physical measurements or setpoints and thus usually obey certain
limits. [...] we assume that an industrial system exhibits a class of values inside
defined minimum and maximum limits."

* Settings: `threshold` 1.0, `discrete_threshold` 10.
* Training: per feature min, max and delta = (max - min) / 2; delta = 0 for features with
  at most `discrete_threshold` distinct values. Alert when value < min - err or
  max + err < value, err = delta * threshold.
* History 0. Score: overshoot / err, overshoot = distance of the value to [min, max];
  1 + overshoot when err = 0 (IPAL alerts on any overshoot there; its own likelihood
  is the bare overshoot).

### HISTOGRAM

"The Histogram approach tracks the process values' distribution within a fixed-sized
window and tests whether it is in line with a histogram seen during training. The
underlying intuition expects a similar distribution of reoccurring values between process
cycles. This approach can detect the existence and absence of frequent value changes.
The histograms are created by counting the number of times each distinct value appears
in a sliding window. We merge them into a single histogram that covers each value's
minimum and maximum occurrences across all distinct fixed-sized windows. [...] Histogram
only applies for process values with a few distinct values."

* Settings: `window_size` 100, `threshold` 1.0, `discrete_threshold` 10,
  *port* `unknown_slack` 100.
* Training (features with <= `discrete_threshold` values; the others are ignored): for
  each value v the min and max of its count over all windows of `window_size` training
  rows, delta_v = (max - min) / 2.
* Detection: an unknown value alerts and is left out of the window; otherwise, once the
  window holds `window_size` known values, alert when a count c_v is outside
  [min_v - err_v, max_v + err_v].
* History. IPAL's window holds the last `window_size` *known* values, which span more
  rows when unknown values were skipped. The port reads `window_size - 1 + unknown_slack`
  rows and is exact while they contain at most `unknown_slack` unknown values of the
  feature; with more, the window cannot be filled and the test is skipped (as IPAL does
  until its window is full).
* Score: `UNKNOWN_SCORE = 2` for an unknown value, else the largest over v of
  overshoot_v / err_v (1 + overshoot_v when err_v = 0); 0 for ignored features.

### STEADYTIME

"The Steadytime approach detects whether a sensor/actuator remains static, i.e., does not
change its value, for a shorter or longer time than seen during training. This approach
is motivated by the observation that an attack, e.g., freezing a sensor/actuator such as
a pressure relief valve, cannot be detected by checking whether a value or the velocity
of a value change remains within certain boundaries. Since a steady state is difficult to
define for noisy sensor data, Steadytime takes only process values into account if the
number of distinct values during training is sufficiently small."

* Settings: `threshold` 1.0, `discrete_threshold` 10, `adjust` True (kept, unused),
  *port* `unknown_slack` 100.
* Training: per discrete feature and value v, the min and max length [tmin_v, tmax_v] of
  its completed runs (all runs but the last; the first counts from the first row),
  delta_v = (tmax_v - tmin_v) / 2; no bounds (never alerts) for a value without a
  completed run.
* Detection: an unknown value alerts and is skipped by the run counting; when the value
  changes, the run that just ended (value v, L known rows) alerts if L is outside
  [tmin_v - err_v, tmax_v + err_v]. The alert is at the row where the run ends, as in IPAL.
* History. Only lengths up to Lmax_v = floor(tmax_v + err_v) can be valid: a run seen for
  Lmax_v + 1 rows alerts whatever its true length, so
  `history = max_v Lmax_v + 1 + unknown_slack` decides exactly like IPAL while the history
  holds at most `unknown_slack` unknown values of the feature (with more, the run is
  counted from the first known row of the history, a lower bound). It is set by the data:
  on real datasets actuators that stay put for hours make it long (thousands of rows),
  which makes window-based attribution (LEMNA) of this detector expensive.
* Score: `UNKNOWN_SCORE` for an unknown value; at a value change overshoot / err_v (1 +
  overshoot when err_v = 0), overshoot = distance of L to [tmin_v, tmax_v]; else 0.

### AUTOREGRESSION

"Autoregression and CUSUM". IPAL marks it deprecated: its AR library (`arsel` of
[RhysU/ar](https://github.com/RhysU/ar), MPL 2.0) does not build with numpy 2. The port
reimplements in numpy what IPAL uses of `arsel` (Burg's method for every order up to
`maxorder`, order selection by the information criterion); no code of that library is
copied.

* Settings: `firstN` None (= 80 % of the training rows), `subtractMean` False, `absrho`
  True (kept, unused: it only affects arsel's decorrelation time), `criterion` "BIC"
  (also AIC, AICC, GIC, MCC; CIC, FIC, FSIC are not ported), `minorder` 1, `maxorder` 500,
  *port* `cusum_window` 100. IPAL's `sensor` (one detector per sensor) and `eval`
  (logging) are not settings of the port, which models every feature.
* Training: per feature the AR polynomial [1, a_1, .., a_p] of the first `firstN` rows;
  on the remaining rows the residual r_t = x_t + a_1 x_{t-1} + ... + a_p x_{t-p} and
  delta = sum |r_t| / (remaining rows).
* Detection: cusum_t = max(0, cusum_{t-1} + |r_t| - delta). **IPAL never decides** (its
  alert is `None`, "TODO decide on anomaly"). The port adds the decision: alert when the
  CUSUM exceeds tau, its largest value over the remaining (held-out, benign) training
  rows: GeCo's rule for its own CUSUM.
* History. IPAL's CUSUM runs from the start of the stream; the port restarts it
  `cusum_window` (W) rows back: equal to IPAL's whenever IPAL's CUSUM was 0 somewhere in
  the last W rows, a lower bound otherwise (on the reference series below, IPAL's AR CUSUM
  rarely returns to 0: delta is a mean, so the CUSUM drifts like a random walk).
  History = W - 1 + the largest order. tau uses the same window.
* Score: cusum / tau; 1 + cusum when tau = 0.
* Since delta is the mean residual (GeCo's drift adds a standard deviation), the CUSUM has
  no negative drift and its maximum grows with the length of a series: tau, the maximum
  over the held-out rows, is exceeded often on longer benign series (on the reference
  test series 700 of 2051 rows). This decision is the port's, not IPAL's; `--tune`
  chooses the threshold like `main_train.py`.

### GECO

"The Generalizable and Comprehensible (GeCo) IDS returns whether a sensor's/actuator's
current value exceeds a threshold of deviation from predicted data over time observed in
the training data and raises an alarm if any observation falls outside that range. The
predictions of the data are based on expected correlations with other sensor/actuator
data."

* Settings: `ignore` [], `max_formel_length` 3, `threshold_factor` 1.1, `cusum_factor` 2,
  *port* `cusum_window` None (automatic), `solver` "lstsq", `batch` 64. IPAL's `cpus`,
  `refit` and `resume` (control of its training process) are not ported.
* Training: for every target sensor, every equation (Sum: a linear combination of the
  previous values of the target and of up to `max_formel_length` other sensors, plus an
  offset; Product: P0 x_t + P1 x_c1 ... x_cr + P2) and every combination, in IPAL's order,
  the parameters are fitted by least squares on the first 80 % of the training pairs
  (previous row -> row); the candidate with the smallest MSE over all pairs is kept
  (the first one on ties). With its errors e: drift = mean|e| + std(e), threshold = the
  largest CUSUM max(0, s + |e| - drift) over the training pairs.
* Detection: s = min(cap, max(0, s + |prediction - value| - drift - 1e-10)),
  cap = threshold * threshold_factor + drift * cusum_factor + 1e-10; alert when
  s > threshold * threshold_factor.
* Search. IPAL fits every candidate with `scipy.optimize.curve_fit` (Levenberg-Marquardt),
  about 2.3 million fits on 51 sensors. Both equations are linear in their parameters,
  so curve_fit converges to the least-squares solution: `solver="lstsq"` computes it in
  closed form from Gram matrices (for collinear regressors, the solution closest to IPAL's
  starting parameters), the MSE too, and ranks the candidates exactly as IPAL. On the
  reference series it selects IPAL's equations with parameters within 3e-6.
  `solver="curve_fit"` runs IPAL's curve_fit candidate by candidate (on the reference:
  IPAL's parameters bit for bit; impractical on a real dataset). The Product of one sensor is
  the Sum of that sensor; IPAL fits it twice (which of the two it keeps depends on
  rounding), the port once, as a Sum.
* History. IPAL's CUSUM runs from the start of the stream; the port restarts it
  `cusum_window` (W) rows back: equal to IPAL's whenever IPAL's CUSUM was 0 in the last W
  rows, else a lower bound (the port can miss an alert of IPAL during a deviation that
  lasts more than W rows, never add one). By default W is the longest run of positive
  CUSUM values on the training series (`state.longest_training_excursion`), so that the
  bounded CUSUM equals IPAL's on every training row, raised to at least 100 and capped at
  1000 rows. History = W.
* Score: s / (threshold * threshold_factor); 1 + s when that level is 0; 0 for ignored
  sensors.

### ISOLATIONFOREST

"Isolation forest classifier."

* Settings (IPAL's, passed to scikit-learn's `IsolationForest`): `n_estimators` 100,
  `max_samples` "auto", `contamination` "auto", `max_features` 1, `bootstrap` False,
  `random_state` None, `warm_start` False. Note IPAL's `max_features: 1` is an int: every
  tree sees ONE random feature (scikit-learn's default is 1.0, all features). With it and
  `contamination: "auto"` the native operating point flags many benign rows of data with
  discrete features (a tree on a two-valued feature leaves half the samples unsplit, which
  scores just above IPAL's 0.5); `--tune` calibrates the threshold instead.
* Training: on the training rows (IPAL ignores labels; `main_train_baseline.py` passes
  the benign training file). Detection: alert when `predict` is -1, i.e.
  `score_samples(x) - offset_ < 0`.
* History 0. Score: `score_samples(x) / offset_` (> 1 exactly when IPAL alerts; with
  "auto" twice the anomaly score of Liu et al.), the same in every column. The fitted
  forest is pickled in `<prefix>.pkl` (IPAL: joblib with its preprocessors); pickles are
  tied to the scikit-learn version that wrote them.

## Training: `main_train_baseline.py`

```sh
python3 main_train_baseline.py KIND DATASET --run_name NAME [--setting key=value ...] [--tune] [--seed S]
python3 -m icsdare train MINMAX SWAT-CLEAN --run-name ipal_minmax     # the same through icsdare
python3 main_train_baseline.py GECO SWAT-CLEAN --run_name ipal_geco --setting max_formel_length=2
python3 main_train_baseline.py HISTOGRAM WADI --run_name ipal_hist_tuned --tune
```

* Data: as `main_train.py`. With `models/<BASE>_scaler.pkl` present the saved scaler is
  used (`purification.common.load_data`, nothing rewritten); otherwise
  `data_loader.load_train_data` fits and saves it. Labels:
  `adversarial.targets.infer_attack_labels`.
* Native operating point (default): fitted on every training row, theta = 1.0,
  window = 1, instance score "max": IPAL's own alarms.
* `--tune`: fitted on the first 80 % of the training rows; theta = a percentile of the
  instance scores of the last 20 % (validation, chronological) and the window are chosen
  on the tuning part of the test file by `purification.calibration.grid_search` (F1,
  FPR <= 0.05, `main_train.py`'s default grids). This is not IPAL's rule.
* Metrics: those of `main_train.py` on the final part of the test file
  (`splits.bounds(...).part("final")`): `detector.detector.detection_rule(instance scores,
  theta, window)` on the scored rows of the part, `Yhat[window-1:]`,
  `normalize_array_length`. Each part of the test file is scored on its own, as
  `main_train.py` cuts it: its first `history` rows are not scored.
* Output: `models/<run_name>/<KIND>-<DATASET>.json` (+ `.pkl` for ISOLATIONFOREST): the
  model under `"baseline"`, and `model_type`, `history`, `best_theta`, `best_window`,
  `instance_score` ("max"), `threshold_percentile` (null when native), `final_f1`,
  `final_precision`, `final_recall`, `final_fpr`, `dataset`, `columns`, `operating_point`,
  `fit_rows`, `train_seed`, `fit_seconds`, `score_seconds` (and the tuning figures with
  `--tune`). A model folder holds one detector.
* `--setting key=value` (repeatable) overrides a setting; the value is read as JSON
  (`100`, `1.5`, `null`, `true`, `["P101"]`) or else as a string. `--seed` (2021) is the
  `random_state` of ISOLATIONFOREST unless given as a setting (IPAL's None is not
  reproducible).

## Equivalence with IPAL

`tests/baselines/make_ipal_reference.py` (run by hand; it needs the IPAL framework and
the `ar` package installed) trains IPAL's **original** classes through `train()` on a state
file of a synthetic benign series (`tests/baselines/synthetic.py`: 3000 rows of a tank,
valve, pump, analyser and operating mode; one JSON line per row with `timestamp`, `state`,
`malicious`), feeds a 2200-row test series with one manipulation per detector to
`new_state_msg()` row by row, and records each row's alert, the features passed to
`raise_alert`, and the CUSUM of Autoregression and GeCo. These outputs (not IPAL's code)
are in `tests/baselines/data/`; `tests/baselines/test_equivalence.py` fits the port on
the same series and compares, without IPAL installed. Result (scikit-learn 1.9.1, numpy 2):

| detector        | rows compared (>= history) | IPAL alarm rows / feature alerts | mismatches (rows / features) |
|-----------------|----------------------------|----------------------------------|------------------------------|
| MINMAX          | 2200                       | 51 / 57                          | 0 / 0                        |
| HISTOGRAM       | 2001                       | 105 / 105                        | 0 / 0                        |
| STEADYTIME      | 1991                       | 9 / 9                            | 0 / 0                        |
| ISOLATIONFOREST | 2200                       | 1141 / (per row)                 | 0                            |
| GECO            | 2100                       | 231 / 328                        | 0 / 0                        |
| AUTOREGRESSION  | IPAL has no alerts: CUSUM compared | orders, coefficients (1e-14), delta (1e-14) equal | CUSUM equal to 4e-12 on the 4265 (row, feature) pairs where IPAL's CUSUM was 0 within the window, lower elsewhere |

GeCo selects the same equation and combination as IPAL for every sensor (parameters
within 3e-6, drift and threshold within 2e-8 relative; bit for bit with
`solver="curve_fit"`). On an earlier version of the test series (the pump toggling every
3 rows for 100 rows) a 10-row window (the longest training excursion) missed 47 feature
alerts of IPAL during that long deviation and added none, which is why the automatic
window is at least 100 rows; at 60 rows and more there was no difference. The same tests pass under Python 3.10 with numpy 1.23.5, scikit-learn 1.2.2 and scipy
1.10.1 (the cluster's versions): the forest of the seed is the same; curve_fit of scipy
1.10.1 stops within 1.2e-6 of the reference's parameters. The Isolation Forest port is
also compared with scikit-learn's `predict` directly (IPAL's rule).
`tests/baselines/test_contract.py` checks the interface: a change of x outside
`[r - history, r]` leaves the score at r unchanged bit for bit, windows of exactly
`history + 1` rows, float32 input, scores >= 0 and `ALERT_FLOOR`.

## Every difference from IPAL

* Inputs are this repository's standardised series (an affine map of each raw feature),
  not IPAL's raw values, rounded to float32. MinMax, Histogram, SteadyTime and Isolation
  Forest decide the same on either; GeCo's Sum equations predict the same, but the
  Product equations of standardised values are not those of raw values, so the search can
  choose differently; Autoregression's Burg fit without mean subtraction depends on the
  data's mean. The equivalence tests give both implementations the same numbers.
* IPAL's FeatureIDS machinery is not ported: no preprocessors, `features` = every column,
  no `trainon`, `save-training`, `allow-none`; NaN is rejected (IPAL replaces it by 0).
* Scores replace IPAL's likelihoods, with IPAL's decision kept exactly (score > 1); the
  err = 0 cases score 1 + overshoot, unknown values `UNKNOWN_SCORE = 2`.
* Bounded histories: Histogram and SteadyTime exact up to `unknown_slack` unknown values
  in the history; Autoregression and GeCo restart their CUSUM `cusum_window` rows back.
  IPAL's stream starts once (at the first test row); the port scores rows >= history.
* SteadyTime's `adjust` information (moving alerts back with ipal-extend-alarms) is not
  produced.
* Autoregression: one model per feature instead of one IDS per `sensor`; Burg's
  recursion with numpy sums (pairwise) instead of Kahan sums and a two-pass mean instead
  of Welford's (coefficients equal to 1e-14 on the reference); criteria CIC, FIC, FSIC not
  ported; `absrho`, `eval` without effect; the decision (CUSUM > tau) is the port's.
* GeCo: closed-form least squares instead of curve_fit by default (optional
  `solver="curve_fit"`); the one-sensor Product is not fitted again; candidates whose MSE
  is not finite are never chosen; no `cpus`, `refit`, `resume`, incomplete models.
* Isolation Forest: `random_state` set by `--seed` in `main_train_baseline.py`; pickle
  instead of joblib.

## Speed (450 000 x 51 synthetic rows, laptop CPU)

Fit on 400 000 x 51 rows, score every row of a 450 000 x 51 series (nine copies of the
synthetic process, standardised; scikit-learn 1.9.1, numpy 2.5). The scores are the same
for float32 and float64 input. Autoregression's fit is Burg's recursion up to order 500;
GeCo's is the full equation search (about 1.1 million Sum and 1.1 million Product
candidates for 51 sensors) in closed form:

| detector        | history | fit     | score  |
|-----------------|---------|---------|--------|
| MINMAX          | 0       | 0.3 s   | 1.2 s  |
| HISTOGRAM       | 199     | 0.6 s   | 1.8 s  |
| STEADYTIME      | 233     | 0.3 s   | 0.7 s  |
| ISOLATIONFOREST | 0       | 1.1 s   | 1.0 s  |
| AUTOREGRESSION  | 279     | 86 s    | 1.4 s  |
| GECO            | 100     | 164 s   | 1.5 s  |

Scoring stays linear in rows x features. GeCo's search grows with the number of
candidates, about d^4 / 3 for d sensors and `max_formel_length` 3 (WADI's ~120 sensors:
roughly 30 times SWaT's; `--setting max_formel_length=2` divides it by about d / 3).
Autoregression's fit holds about six float64 copies of the fitted rows (WADI: a few GB).

## References

* K. Wolsing, E. Wagner, A. Saillard, M. Henze. IPAL: Breaking up Silos of
  Protocol-dependent and Domain-specific Industrial Intrusion Detection Systems. RAID 2022.
  doi:10.1145/3545948.3545968. Code: github.com/ipal-ids/ipal_ids_framework (MIT).
* K. Wolsing, E. Wagner, L. Lux, K. Wehrle, M. Henze. GeCos Replacing Experts:
  Generalizable and Comprehensible Industrial Intrusion Detection. 34th USENIX Security
  Symposium, 2025 (https://www.usenix.org/conference/usenixsecurity25/presentation/wolsing;
  USENIX papers have no DOI).
* IPAL's README credits MinMax, Histogram and SteadyTime to doi:10.1007/978-3-031-17143-7_28
  ("Can Industrial Intrusion Detection Be SIMPLE?", ESORICS 2022), Autoregression to
  doi:10.1145/3243734.3243781 and doi:10.1145/2664243.2664277, Isolation Forest to
  doi:10.1145/3387940.3391486 (DOIs as listed there, not checked further).
