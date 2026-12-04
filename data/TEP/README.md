# TEP: the Tennessee Eastman Process manipulations of Fung et al.

A simulated chemical process (Tennessee Eastman: reactor, condenser, separator,
stripper, compressor), 53 features (41 measurements, 12 manipulated variables), 2000 rows
per simulated hour. Fung et al. (NDSS 2024) ran their modified simulator
([pwwl/tep-attack-simulator](https://github.com/pwwl/tep-attack-simulator), MATLAB,
BSD-3) once without attacks (training file) and 286 times with one manipulation each:
one feature changed for two hours (rows 10000-14000 of 96001), with a known pattern and
magnitude. Because the manipulated feature is known for every run, this is the benchmark
for **attribution** (`attribution/README.md`); it also gives 286 small test files for
the detectors.

## Obtain

Both parts are **public**, no request. Nothing of them is in this repository.

1. **Training file** (83 MB), from the code of the paper (Apache-2.0):
   ```sh
   python3 data/TEP/prepare_TEP.py train
   ```
   downloads `TEP_train.csv` from `pwwl/ics-anomaly-attribution` (commit `91e6947`) and
   checks its MD5.
2. **Manipulations** (7 GB archive, 24 GB extracted, CC BY 4.0): "Dataset of
   Manipulations on the Tennessee Eastman Process", KiltHub,
   <https://doi.org/10.1184/R1/23805552>, file `tep-manipulations.tar.gz`. Download it
   from the page, or
   ```sh
   python3 data/TEP/prepare_TEP.py download        # into data/TEP/, MD5 checked
   ```
   then extract all of it, or only what you need:
   ```sh
   python3 data/TEP/prepare_TEP.py extract data/TEP/tep-manipulations.tar.gz
   python3 data/TEP/prepare_TEP.py extract ARCHIVE --patterns cons --magnitudes p2s p5s
   python3 data/TEP/prepare_TEP.py extract ARCHIVE --select cons_p2s_s1 line_m2s_a3
   ```
   Every extracted file goes to `data/TEP/manipulations/TEP_test_<manipulation>.csv` and
   is checked (96001 rows, 53 features and the label `Atk`, attack on rows 10000-14000).
   `cons_p2s_s1` is also copied to `data/TEP/TEP_test.csv`, the test file of the dataset
   `TEP` (keep it in the selection).

The archive can be deleted after the extraction.

## The attack-free twin

The training file is the same simulation the manipulations restart from: every
manipulation file is equal to `TEP_train.csv` up to row 10000, and after it differs only
by what the manipulation did (directly and through the process). The training file row by
row is therefore the **attack-free twin** of every manipulation run; the attribution
benchmark uses it to tell the manipulated feature from the features that react to it
(`attribution/EVALUATION.md`, `main_attribution.py --twin`). It also means the detectors
were trained on the benign trajectory of the attacked rows; Fung et al. used the same
setup.

## Manipulation names

`<pattern>_<magnitude>_<location>`, e.g. `line_m2s_a3`:

| Part | Values |
|---|---|
| pattern | `cons`, `csum`, `line` (as named by Fung et al.) |
| magnitude | `p2s`, `m2s`, `p3s`, `p5s`: +2, −2, +3, +5 standard deviations |
| location | `s<k>`: measurement k (column k); `a<k>`: manipulated variable k (column 41 + k) |

Some combinations failed in the simulator and are not in the archive (the skip list of
`process_matlab_TEP.py`). `attack_table.tep_attack` turns a name into the attack and its
ground truth; the loader renames the 12 manipulated variables `... (MV)` (the CSV files
repeat the names A Feed, E Feed, A and C Feed).

## In the code

| Name | Training file | Test file |
|---|---|---|
| `TEP` | `TEP_train.csv` | `TEP_test.csv` (= `cons_p2s_s1`) |
| `TEP:<manipulation>` | `TEP_train.csv` (same scaler) | `manipulations/TEP_test_<manipulation>.csv` |

Train on `TEP`: `main_train.py` chooses percentile and window on the first 30% of
`TEP_test.csv`, which contains the attack (rows 10000-14000 of 96001); the last 70% has
no attack, so its F1 is not meaningful. Then evaluate and explain the detector on every
manipulation, on the whole file:

```sh
bash setup_run_name.sh tep_cnn_s7
python3 main_train.py CNN TEP --run_name tep_cnn_s7 --seed 7 --detect_params_metrics F1
python3 -m tools.evaluate_detectors --dataset TEP:line_p5s_s7 --parts all --out outputs/evaluation/TEP_line_p5s_s7 models/tep_cnn_s7
python3 main_attribution.py --model-dir models/tep_cnn_s7 --dataset TEP:line_p5s_s7
sbatch --array=0-19 --export=ALL,MODELS="models/tep_*" slurm/tep_manipulations.sbatch   # all of them
python3 -m tools.attribution_summary outputs/attribution --by model_type pattern magnitude
```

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

and the dataset: Fung, Zeng, Bauer, *Dataset of Manipulations on the Tennessee Eastman
Process*, Carnegie Mellon University, KiltHub, doi 10.1184/R1/23805552 (CC BY 4.0).
