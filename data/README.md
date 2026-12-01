# Datasets

**No dataset is in this repository** (except the small BATADAL archive inherited from the
original code): every user obtains each dataset from its owner, under the owner's terms,
and prepares it with the scripts here. Git ignores every data file under `data/`; only
the preparation scripts, the READMEs and the attack tables (`*/attacks*.json`, which hold
rows and names, never a reading of a plant) are tracked.

| Dataset | Process | Access | Where | Licence / terms | Size | Prepare | Names in the code |
|---|---|---|---|---|---|---|---|
| SWaT (A1, Dec 2015) | water treatment, 6 stages | **request** (iTrust form, see below) | iTrust, SUTD | iTrust terms of usage: no redistribution | – | `cd data/SWAT`, then `SWAT/README.md` | `SWAT`, `SWAT-CLEAN` |
| WADI (A1, Oct 2017) | water distribution | **request** (same form) | iTrust, SUTD | iTrust terms of usage | – | `cd data/WADI`, then `WADI/README.md` | `WADI`, `WADI-CLEAN` |
| BATADAL (Erba et al.'s 15-minute re-simulation) | water distribution (C-Town, EPANET) | included: `BATADAL.tar.gz` | this repository (from the original code) | see below | 7 MB | `cd data && tar -xvf BATADAL.tar.gz` | `BATADAL` (attacks 1-7), `BATADAL-2` (8-14), `BATADAL-2-WB` (8-14 concealed) |
| HAI 21.03 | boiler, turbine, water treatment + HIL simulator | **open download** | [github.com/icsdataset/hai](https://github.com/icsdataset/hai) | public; cite Shin et al. (see `HAI/README.md`) | 190 MB (gzip) | `python3 data/HAI/prepare_HAI.py` | `HAI` |
| TEP manipulations (Fung et al.) | chemical process (Tennessee Eastman) | **open download** | [KiltHub, doi 10.1184/R1/23805552](https://doi.org/10.1184/R1/23805552) and [pwwl/ics-anomaly-attribution](https://github.com/pwwl/ics-anomaly-attribution) | CC BY 4.0 (manipulations); Apache-2.0 repository (training file) | 7 GB archive, 24 GB extracted + 83 MB | `python3 data/TEP/prepare_TEP.py train`, then `download` and `extract` (`TEP/README.md`) | `TEP`, `TEP:<manipulation>` |

`prepare_HAI.py` and `prepare_TEP.py` run from the repository root and check what they
download (hashes) and the labels against the attack table. The SWaT and WADI scripts
(inherited from the original code) run from their own folder: `hash_*.py` checks the
downloaded files, `process_*.py` writes the training and test files;
`python3 -m pytest tests/test_attack_table.py` then checks the attack tables against the
labels the scripts write.

## SWaT and WADI: how to request them

1. Fill in the form at **<https://www.sutd.edu.sg/itrust/request-for-datasets/>**: full
   name, university or organisation (no abbreviations), **institutional e-mail address**
   (personal addresses are refused), the datasets (tick SWaT and WADI), organisation
   category (academia/research), region, and acceptance of the
   [terms of usage](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/terms-of-usage/).
2. iTrust answers within about three working days with a download link.
3. The terms forbid redistribution: **every person requests the data**, students
   included; do not pass the files on, do not put them in a repository or a shared
   folder outside the cluster account of who requested them.
4. Download the files named in `SWAT/README.md` (SWaT.A1 & A2_Dec 2015, folder
   `Physical`) and `WADI/README.md` (WADI.A1_9 Oct 2017), check them with `hash_*.py`,
   process them with `process_*.py`.
5. Papers that use them must credit "iTrust, Centre for Research in Cyber Security,
   Singapore University of Technology and Design".

## HAI and TEP

Open datasets: `HAI/README.md` and `TEP/README.md` (download, check, prepare, train a
detector, cite).

## Attack tables

`SWAT/attacks.json`, `WADI/attacks.json`, `BATADAL/attacks.json`,
`BATADAL/attacks_2.json` and `HAI/attacks.json` describe every labelled attack of the
test file (read them with `attack_table.py` in the repository root; the TEP table is
built from the name of the manipulation):

| Key | Content | Source |
|---|---|---|
| `id`, `doc` | documented attack number(s); a labelled run can join two documented attacks (SWaT 10+11, WADI 3+4) | iTrust documentation |
| `start`, `end` | rows of the test file, end exclusive: exactly the labels written by `process_SWaT.py` / `process_WADI.py` (corrected times: `../swat-corrections.md`, `../wadi-corrections.md`) | this repository |
| `description`, `attack_points`, `ipal` | description, manipulated components and IPAL's own interval | [ipal_datasets](https://github.com/ipal-ids/ipal_datasets) (commit `2fae854`, MIT) |
| `targets`, `manipulations` | attacked features and, per manipulated feature, pattern (`cons` constant, `line` ramp) and magnitude in standard deviations: the ground truth of `attribution/` | [ics-anomaly-attribution](https://github.com/pwwl/ics-anomaly-attribution) (commit `91e6947`, Apache-2.0), `utils/attack_utils.py` |
| `note` | a remark on the attack (merged documented attacks, IPAL's WADI 9 date, HAI points not recorded) | this repository |
| `time` (HAI only) | `time` column of the first and last row of the attack | the HAI files |
| `files` (HAI only, top level) | rows of each of the five test files in `HAI_test.csv` | `HAI/prepare_HAI.py` |

BATADAL: the files of `BATADAL.tar.gz` are not the original hourly BATADAL but its
15-minute re-simulation by Erba et al. (ACSAC 2020,
[scy-phy/ICS-Evasion-Attacks](https://github.com/scy-phy/ICS-Evasion-Attacks), `Data/BATADAL`,
with the original names L_Tk -> PRESSURE_Tk, F_PUk -> FLOW_PUk, S_PUk -> STATUS_PUk).
`test_dataset_1.csv`, the test file of this repository, holds BATADAL's attacks 1-7 in
the documented order and duration (within one hour) but not at the documented times;
`test_dataset_2.csv` (dataset `BATADAL-2`) holds attacks 8-14 and
`test_whitebox_attack.csv` (`BATADAL-2-WB`) the same series after Erba et al.'s white-box
concealment, computed against their own autoencoder: a ready-made transfer test of
concealment for the detectors trained on `BATADAL` (same training file and scaler).
Evaluate them on the whole file (`--parts all`). Pattern and magnitude of the BATADAL
manipulations are not documented.

They hold no reading of the plant. IPAL's WADI attack 9 is a day early (the documented
date 10/10/17 is a typo for 10/11/17, see `../wadi-corrections.md`); the rows here are the
corrected ones.

## BATADAL

The smallest dataset, provided as `BATADAL.tar.gz` (inherited from the original
repository). Unpack it from this folder:
```sh
cd data && tar -xvf BATADAL.tar.gz
```

These files are Erba et al.'s 15-minute re-simulation of the BATADAL data (see above and
`NOTICE`); the original hourly data are at https://www.batadal.net/data.html. We thank and
credit the authors of the dataset and its paper:
  - Riccardo Taormina and Stefano Galelli and Nils Ole Tippenhauer and Elad Salomons and Avi Ostfeld and Demetrios G. Eliades and Mohsen Aghashahi and Raanju Sundararajan and Mohsen Pourahmadi and M. Katherine Banks and B. M. Brentan and Enrique Campbell and G. Lima and D. Manzi and D. Ayala-Cabrera and M. Herrera and I. Montalvo and J. Izquierdo and E. Luvizotto and Sarin E. Chandy and Amin Rasekh and Zachary A. Barker and Bruce Campbell and M. Ehsan Shafiee and Marcio Giacomoni and Nikolaos Gatsis and Ahmad Taha and Ahmed A. Abokifa and Kelsey Haddad and Cynthia S. Lo and Pratim Biswas and M. Fayzul K. Pasha and Bijay Kc and Saravanakumar Lakshmanan Somasundaram and Mashor Housh and Ziv Ohar; "The Battle Of The Attack Detection Algorithms: Disclosing Cyber Attacks On Water Distribution Networks." Journal of Water Resources Planning and Management, 144 (8), August 2018.
