# Evaluating attributions of ICS anomaly detectors

One protocol for every attribution method and every detector of ICS-DARE, taken from
the published evaluations of attributions for industrial control systems (Fung et al.
first of all) and of explanations in security, with reference methods that show what an
explanation adds over looking at the data. The code: `main_attribution.py` (attacks),
`tools/attribution_synthetic.py` (synthetic benchmark), `tools/attribution_report.py`
(tables and tests), `attribution/protocol.py`, `properties.py`, `ranking.py`.

## Ground truth

An attack is a set of **manipulated features** (`attack_table.py`): the targets of Fung et
al. for SWaT and WADI, the attack points of IPAL for BATADAL and HAI (HAI attacks 4, 5,
16, 25, 38 manipulate points that are not recorded and are skipped), and the TEP
manipulations of Fung et al., where one feature, its pattern and its magnitude are known
by construction (`data/TEP/README.md`). Fung et al.'s Table II uses the 89 constant ones
(`cons`, magnitudes +2, −2, +3, +5 standard deviations, every sensor and actuator); the
archive also has 100 constant-sum (`csum`: a constant added to the true value, which keeps
its noise) and 97 linear ones (`line`: a ramp from the true value), the "stealthier"
manipulations of their Appendix D (Table X, on 5 of them). All 286 are evaluated:
`python3 data/TEP/prepare_TEP.py extract ARCHIVE`.

## Accuracy: where the manipulated feature is ranked

For each pair (attack, manipulated feature) and each method, the rank of the feature
among the d features (1 = largest attribution; ties count against it):

| Metric | Definition | Source |
|---|---|---|
| AvgRank | rank / d, averaged over pairs (0.25: on average in the top quarter) | Fung et al., Sec. III-D |
| top-1, top-5, top-10 | share of pairs ranked within k | Fung et al., Table III |
| `rank_first`, `rank_mean`, `rank_best`, `rank_tavg` | at the first explained row; mean and best over the `--samples` rows; of the time-averaged, row-normalised attribution | Fung et al., code (`main_feature_properties.py`) |
| Recall@k | share of an attack's manipulated features in the top k, per attack; matters for multi-point attacks | Mishra et al., ECML PKDD 2026 |
| stage top-1 | the stage of the manipulated feature ranked first, a stage scored by its largest feature attribution (SWaT P1-P6, WADI 1/2/2A/2B/3, HAI P1-P4, TEP five units) | process-level evaluation of ShaTS (Franco de la Peña et al., 2025) |

Avdalović et al. (2025) use the same normalised AvgRank and top-k on WADI, so the numbers
are comparable across these papers.

## Timing: which rows are explained

| Timing | First explained row | Source |
|---|---|---|
| `early` | the attack start: the input window ends where the attack begins | the "ideal" timing of the ported code |
| `best-guess` | the input window starts at the attack start (start + L; the start itself for an autoencoder) | Fung et al., Sec. IV-B ("best-guess", the start is not known in practice) |
| `practical` | the first detection: the window immediately precedes it | Fung et al., Sec. IV-B (the timing of prior work) |
| `practical+N` | N rows after the detection | Fung et al., Sec. IV-D: their best ensemble explains 25-50 s after detection |

**Detection.** `--detection model` uses the detector as deployed (threshold and window of
its `.json`). `--detection percentile` is Fung et al.'s rule: a score above the 99.95th
percentile of the scores on the validation part of the training file, any row of the
attack, no window (they used 99.5 for AR and PASAD: `--detection-percentile 99.5`).

The report breaks the practical timing down by detection delay, [0, 49], [50, 99] and
100+ rows, and "late only" (50+), and compares detected with missed attacks (Fung et al.,
Fig. 5: early detections are harder to attribute; ML attributions at the best-guess
timing work as well on missed attacks).

## Properties of the attacks (Fung et al., Table V)

At the best-guess timing (`--properties-timing`), per method, over the pairs:

* **magnitude**: |x'_j − mean x_j| / std x_j against the benign distribution (the attack
  table's value where documented, otherwise from the data, `properties.magnitude`);
  Pearson correlation of log magnitude and AvgRank, with the t-test of no correlation;
* **feature type**: sensor, continuous actuator, categorical actuator
  (`properties.feature_types`: an actuator with at most five values in the training file
  is categorical); one-way ANOVA (their F(2, 153));
* **single or multi-point**: one-way ANOVA (their F(1, 154)).

A p-value below 0.05 / 3 (Bonferroni over the three tests) is marked.

## Ensemble

Fung et al.'s s_AVG-β (Sec. IV-D): the row-normalised MSE, SM and LEMNA attributions
summed, with weight β on SM and LEMNA for actuators: MSE + SM + LEMNA for a sensor,
MSE + β SM + β LEMNA for an actuator. β = 2.5 was their best (β in 1.5-3.25 beat the plain
average). Here `ensemble` (β = 1) and `ensemble-b2.5`, over `--ensemble` (default the
requested ones among MSE, SM, LEMNA) and `--ensemble-beta`.

## Synthetic benchmark (Fung et al., Appendix C)

`tools/attribution_synthetic.py`: a benign window X and the detector's prediction Y = F(X)
(zero error); feature j shifted by 2 standard deviations over the whole window; the rank
of j in the attribution of F(X') against Y, for every j. No process noise and no plant
response: a method that fails here fails on the detector itself. Fung et al. used one
window (training row 50000, `--rows 50000`) and found SM, SHAP and LEMNA ahead of MSE on
every dataset and architecture. Two variants: `--target observed` is what their code does
(the recorded next row, so the error is not zero), `--where window+target` keeps the
shift in the target row too, as a manipulation that lasts does. The second matters
because the benchmark as published puts the anomaly only in the input window, where MSE
cannot see it, while a real manipulated sensor is also in the observed row.

## Does the attribution explain the detector?

Rank accuracy says whether a method points at the manipulated feature, not whether it
explains the detector. Three checks:

* **Deletion** (`--deletion K`): for each explained row, the features are deleted in the
  order of the attribution and the anomaly score recomputed; s_k / s_0 after k deletions,
  its mean over k = 1..K (AUC: lower is more faithful), its value at k = m manipulated
  features, and the oracle that deletes exactly the manipulated ones. LEMNA's
  feature-deduction test (Guo et al., CCS 2018) and the descriptive accuracy of Warnecke et
  al. (EuroS&P 2020). For ICS the deleted value is the feature's last value before the
  attack, set on the rows from the attack start on in the input window and the observed
  row: deleting a feature undoes its manipulation, and what precedes the attack stays.
  `--deletion-reference mean` uses the training mean instead.
* **Model randomisation** (`--randomization`): the same attributions for the detector with
  re-initialised weights; the Spearman correlation per row should be low. An attribution
  that stays the same does not depend on what the detector learned (Adebayo et al.,
  NeurIPS 2018). Neural detectors only.
* **Reference methods**: `VALUE` (the input window in standard deviations from the
  training mean: what is unusual in the data, no detector), `ZSCORE` (the same for the
  observed row: the error of a detector that always predicts the mean) and `RANDOM`
  (expected AvgRank 0.5). A method that does not beat `VALUE` and `ZSCORE` ranks features
  by how unusual their values are, which needs no detector. Fung et al.'s LEMNA
  (`LEMNA-FUNG`) is proportional to the input values (README), so it should match `VALUE`.

## Cause or symptom: the attack-free twin (TEP)

A manipulation propagates through the control loops: the controller acts on the false
reading and the process moves other features, often more than the manipulation itself
(on `cons_p2s_s8`, +2 std on the reactor level moves the separator coolant temperature by
−11.6 std within 72 rows). The detector's anomaly score is then made mostly of these
**symptoms**, and an attribution that is faithful to the detector points at them, not at
the **root cause**: explaining the detector and finding what was manipulated are different
tasks. TEP makes this measurable because every manipulation run restarts from the
attack-free simulation, which is the training file: the two are equal up to the attack
(checked), so the training file row by row is the **twin** of the attacked run, and
x − twin is exactly what the attack did. With `--twin` (default for TEP), for the first
explained row of every attack and timing:

* **effect** of the attack on each feature in the explained context (input window and
  observed row, from the attack start): max |x − twin| / std; a **symptom** is a
  non-manipulated feature with effect above `--symptom-threshold` (1 std);
* per method (`ranks.csv`, report table `cause`): whether the root cause is ranked above
  every symptom (`root_first_affected`), the best symptom rank, the shares of root cause,
  symptoms and unaffected features in the top 5, and the Spearman correlation of the
  attribution with the effect (`effect_spearman`: how much it follows the attack's
  footprint);
* per attack (`twin.csv`, report table `twin`): the anomaly score left when the twin's
  values replace the root cause only, the symptoms only, both, every feature (the
  attack-free context). How much of the alarm the root cause carries, with no assumption
  on what a "deleted" value is. `--deletion-reference twin` uses the same exact undo in
  the deletion check.

An unaffected feature can also get the largest error: the forecaster predicts it from
inputs the attack changed (the "smearing" of contribution plots in process monitoring,
Westerhuis et al. 2000, Van den Kerkhof et al. 2013). The point is known outside ICS
security (contribution plots do not separate cause from effect, Reis & Gins 2017; causal
root-cause analysis, Budhathoki et al. 2022; "true to the model or true to the data",
Chen et al. 2020); in ICS it is noted in passing (Kravchik & Shabtai 2022: from historian
data "the causality is lost"; Fung et al.: drift at late detections, treated as timing).
Measuring it against the twin is what this benchmark adds.

## Looking back from the alarm

Attribution is possible only at the alarm (`practical` and later timings: `early` and
`best-guess` need the attack start, which an operator does not know, and are kept as
Fung et al.'s references). `LOOKBACK` (`lookback.py`) ranks the features by when their own
anomaly began, looking back from the alarm over the whole history: the manipulated
feature deviates first, the symptoms follow. It is compared with the attribution methods
on the same alarms and scored with the same ranks and cause/symptom metrics.

## The papers after Fung et al.

Each paper after Fung et al. on attribution for ICS and industrial time series enters
the benchmark twice: its attribution method runs on every detector, and its own detector
is one more detector, explained by every method (README, "The papers after Fung et al.").

| Paper | Attribution | Its detector | Evaluated there on |
|---|---|---|---|
| Franco de la Peña et al., ShaTS, arXiv 2506.01450 (2025) | `SHATS` (`shats.py`) | stacked BiLSTM classifier, supervised (`BILSTM`; on TEP cross-fitted over the attacked features) | SWaT |
| Mishra et al., Conditional Attribution, ECML PKDD 2026 | `CONDATTR` (`condattr.py`) | temporal VAE of a 50-row window (`TVAE`) | SWaT, MSDS, a blast furnace |
| Avdalović et al., FM-based attack attribution, arXiv 2503.01229 (2025) | `FM` (`fm.py`) | Fung et al.'s CNN and LSTM (2 layers, 64 units, 50 rows) | SWaT, WADI |
| Koistinen et al., STA-GNN, arXiv 2603.10676 (2026) | `STAGNN` (`stagnn.py`: per-node error, attention graphs) | spatio-temporal attention GNN forecaster (`STAGNN`) | SWaT (physical and network data) |

On the detectors of the other papers the methods are compared on the same attacks and
timings; on a supervised detector (`BILSTM`) the explained runs are those its fold did
not train on. `STAGNN` equals `MSE` on the STA-GNN detector (its score is the mean
per-node squared error) and does not apply to the others; `MSE`, `LEMNA-FUNG` and `SHAP`
do not apply to the classifier (no per-feature error).

## Running it

```sh
python3 data/TEP/prepare_TEP.py extract data/TEP/tep-manipulations.tar.gz        # cons, csum, line
# Fung et al.'s detectors (also FM's): two layers, 64 units, 50 rows of history
python3 main_train.py CNN TEP --run-name tep_cnn_fung --cnn-model-params-layers 2 \
    --cnn-model-params-units 64 --cnn-model-params-history 50
# the detectors of the later papers
python3 main_train.py STAGNN TEP --run-name tep_stagnn_koistinen
python3 main_train.py TVAE TEP --run-name tep_tvae_condattr --train-params-epochs 300
python3 main_train_classifier.py --run-name tep_bilstm_shats          # two folds + folds.json
for d in tep_cnn_fung tep_gru_fung tep_lstm_fung tep_stagnn_koistinen tep_tvae_condattr tep_bilstm_shats; do
for m in data/TEP/manipulations/TEP_test_*.csv; do
  n=$(basename "$m" .csv); n=${n#TEP_test_}
  python3 main_attribution.py --model-dir models/$d --dataset "TEP:$n" --detection percentile \
      --methods MSE SM SG IG EG LEMNA LEMNA-FUNG SHAP SHATS CONDATTR FM STAGNN LOOKBACK LOOKBACK-ZR VALUE ZSCORE RANDOM \
      --timing early best-guess practical practical+25 --lemna-rows 3 --deletion 10 --deletion-reference twin
done; done   # methods that do not apply to a detector are skipped (config.json: not_applicable)
python3 -m tools.attribution_synthetic --model-dir models/tep_cnn_fung --dataset TEP --windows 10
python3 -m tools.attribution_report outputs/attribution --by model_type pattern
```

## What matches Fung et al. and what does not

Same: AvgRank and top-k, the best-guess and practical timings, the percentile detection
rule, the magnitude, feature-type and multi-point tests with Bonferroni, the β ensemble,
the synthetic benchmark, the TEP manipulations. Different: our forecasters predict the
next row (theirs skipped one); our `LEMNA` is the method of the LEMNA paper and theirs is
`LEMNA-FUNG` (README); LIME and the counterfactual scores are not ported; SHAP needs the
`shap` package; Table V pools SWaT, WADI and TEP, the report pools whatever runs it is
given (`--by`).

## References

* C. Fung, E. Zeng, L. Bauer. Attributions for ML-based ICS Anomaly Detection: From Theory
  to Practice. NDSS 2024. doi:10.14722/ndss.2024.23216
* W. Guo, D. Mu, J. Xu, P. Su, G. Wang, X. Xing. LEMNA: Explaining Deep Learning based
  Security Applications. ACM CCS 2018.
* A. Warnecke, D. Arp, C. Wressnegger, K. Rieck. Evaluating Explanation Methods for Deep
  Learning in Security. IEEE EuroS&P 2020.
* J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, B. Kim. Sanity Checks for
  Saliency Maps. NeurIPS 2018.
* S. Mishra, K. Patil, C. Schockaert, D. Stricker, J. Rambach. Conditional Attribution for
  Root Cause Analysis in Time-Series Anomaly Detection. ECML PKDD 2026. arXiv:2604.17616
* M. Franco de la Peña, Á. L. Perales Gómez, L. Fernández Maimó. ShaTS: A Shapley-based
  Explainability Method for Time Series Artificial Intelligence Models applied to Anomaly
  Detection in Industrial Internet of Things. arXiv:2506.01450, 2025.
* A. Avdalović, J. Khoury, A. Taha, E. Bou-Harb. Enhancing Network Security Management in
  Water Systems using FM-based Attack Attribution. arXiv:2503.01229, 2025.
* M. Kravchik, A. Shabtai. Efficient Cyber Attack Detection in Industrial Control Systems
  Using Lightweight Neural Networks and PCA. IEEE TDSC 19(4), 2022.
  doi:10.1109/TDSC.2021.3050101
* J. A. Westerhuis, S. P. Gurden, A. K. Smilde. Generalized contribution plots in
  multivariate statistical process monitoring. Chemometrics and Intelligent Laboratory
  Systems 51, 2000. doi:10.1016/S0169-7439(00)00062-9
* P. Van den Kerkhof, J. Vanlaer, G. Gins, J. F. M. Van Impe. Analysis of smearing-out in
  contribution plot based fault isolation for Statistical Process Control. Chemical
  Engineering Science 104, 2013. doi:10.1016/j.ces.2013.08.007
* M. S. Reis, G. Gins. Industrial Process Monitoring in the Big Data/Industry 4.0 Era: from
  Detection, to Diagnosis, to Prognosis. Processes 5(3), 2017.
* K. Budhathoki, L. Minorics, P. Blöbaum, D. Janzing. Causal structure-based root cause
  analysis of outliers. ICML 2022.
* H. Chen, J. D. Janizek, S. Lundberg, S.-I. Lee. True to the Model or True to the Data?
  arXiv:2006.16234, 2020.
* K. Koistinen, K. Hellsten, J. Herttuainen, K. K. Kaski. Spatio-Temporal Attention Graph
  Neural Network: Explaining Causalities With Attention. arXiv:2603.10676, 2026.
* J. J. Downs, E. F. Vogel. A plant-wide industrial process control problem. Computers &
  Chemical Engineering 17(3), 1993 (the TEP units).
