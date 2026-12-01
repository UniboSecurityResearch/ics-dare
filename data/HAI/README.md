# HAI 21.03

HIL-based Augmented ICS security dataset (Shin et al.): a boiler, a turbine and a
water-treatment testbed coupled through a hardware-in-the-loop simulator of thermal and
pumped-storage hydropower generation; one row per second, 79 recorded points, 50
labelled attacks in the test files. Version 21.03, the one transcribed by IPAL (whose attack points the attack table
uses).

## Obtain

The dataset is **public**, no request: <https://github.com/icsdataset/hai/tree/master/hai-21.03>
(8 files, 190 MB gzip). Nothing of it is in this repository.

```sh
python3 data/HAI/prepare_HAI.py            # downloads the 8 files into data/HAI/raw/, checks them, prepares
```

Without Internet on the machine (e.g. the cluster), download `train1..3.csv.gz` and
`test1..5.csv.gz` elsewhere, copy them into one folder and run
`python3 data/HAI/prepare_HAI.py --raw FOLDER`. The script checks each file against the
git hash of the version used here (commit `2a814ce` of the HAI repository) and stops if
one differs.

It writes `data/HAI/HAI_train.csv` (train1, train2, train3 in this order) and
`data/HAI/HAI_test.csv` (test1 to test5), and checks that the test labels are exactly
the attack table `data/HAI/attacks.json`.

## In the code

Dataset name `HAI`. Features: every column except `time` and the labels `attack`,
`attack_P1..P3`; label `attack`. Train a detector like the others, e.g.

```sh
bash setup_run_name.sh hai_cnn_s7
python3 main_train.py CNN HAI --run_name hai_cnn_s7 --seed 7 \
    --cnn_model_params_layers 3 --cnn_model_params_history 100 --cnn_model_params_units 128 \
    --detect_params_metrics F1 --detect_params_max_fpr 0.05
```

(the architecture of the reference SWaT CNN, `CNN-SWAT-CLEAN-l3-hist100-kern3-units128`:
a starting point, not tuned for HAI; without these options `main_train.py` uses its own
defaults, see `--help`).

Notes:
* the training and test files are several recordings put one after the other: the rows
  where one file ends and the next begins are not consecutive in time (`files` in
  `attacks.json` gives the borders), so a few windows of the sequence models span two
  recordings; every test file starts and ends without attack;
* attack ids are IPAL's (1 to 50 in time order); HAI itself does not number them;
* the attack points `P2_AutoSD`, `P2_SCO` and `P2_LCV01D` are not recorded in the data,
  so attacks 4, 5, 16, 25 and 38 (on those points only) have no attribution ground
  truth, and several others have fewer targets than attack points (`note` in the table);
* actuators are not recognised by name (`adversarial/targets.py`): every point is
  modifiable by the adversarial attacks unless `--protected-cols` says otherwise.

## Cite

```bibtex
@inproceedings{shin2021hai,
  author    = {Shin, Hyeok-Ki and Lee, Woomyo and Yun, Jeong-Han and Min, Byung-Gi},
  title     = {Two {ICS} Security Datasets and Anomaly Detection Contest on the {HIL}-Based Augmented {ICS} Testbed},
  booktitle = {Cyber Security Experimentation and Test Workshop (CSET)},
  year      = {2021},
  pages     = {36--40},
  doi       = {10.1145/3474718.3474719}
}
```
