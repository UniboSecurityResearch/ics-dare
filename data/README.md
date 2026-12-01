### Datasets

Each of the provided datasets lives in its own directory here.  
For most of the datasets, the files are too large and cannot be version controlled with git.  
Enter any of the directories provided for a description on how to obtain and process the data.   

### Attack tables

`SWAT/attacks.json`, `WADI/attacks.json` and `BATADAL/attacks.json` describe every
labelled attack of the processed test file (read them with `attack_table.py` in the
repository root):

| Key | Content | Source |
|---|---|---|
| `id`, `doc` | documented attack number(s); a labelled run can join two documented attacks (SWaT 10+11, WADI 3+4) | iTrust documentation |
| `start`, `end` | rows of the test file, end exclusive: exactly the labels written by `process_SWaT.py` / `process_WADI.py` (corrected times: `../swat-corrections.md`, `../wadi-corrections.md`) | this repository |
| `description`, `attack_points`, `ipal` | description, manipulated components and IPAL's own interval | [ipal_datasets](https://github.com/ipal-ids/ipal_datasets) (commit `2fae854`, MIT) |
| `targets`, `manipulations` | attacked features and, per manipulated feature, pattern (`cons` constant, `line` ramp) and magnitude in standard deviations: the ground truth of `attribution/` | [ics-anomaly-attribution](https://github.com/pwwl/ics-anomaly-attribution) (commit `91e6947`, Apache-2.0), `utils/attack_utils.py` |

BATADAL: the files of `BATADAL.tar.gz` are not the original hourly BATADAL but its
15-minute re-simulation by Erba et al. (ACSAC 2020,
[scy-phy/ICS-Evasion-Attacks](https://github.com/scy-phy/ICS-Evasion-Attacks), `Data/BATADAL`,
with the original names L_Tk -> PRESSURE_Tk, F_PUk -> FLOW_PUk, S_PUk -> STATUS_PUk).
`test_dataset_1.csv`, the test file of this repository, holds BATADAL's attacks 1-7 in
the documented order and duration (within one hour) but not at the documented times;
`test_dataset_2.csv` holds attacks 8-14 and `test_whitebox_attack.csv` the same series
with Erba et al.'s white-box concealment: neither is loaded by `data_loader.py` yet.
Pattern and magnitude of the BATADAL manipulations are not documented.

They hold no reading of the plant. IPAL's WADI attack 9 is a day early (the documented
date 10/10/17 is a typo for 10/11/17, see `../wadi-corrections.md`); the rows here are the
corrected ones.

### BATADAL

For the BATADAL dataset, the smallest dataset and the one used in the demo, we have provided a tar file at `BATADAL.tar.gz`.
Simply unpack this file with:
```sh
tar -xvf BATADAL.tar.gz
```

This dataset was collected from: https://www.batadal.net/data.html  
We would like to thank and credit the authors of the dataset and its corresponding paper:
  - Riccardo Taormina and Stefano Galelli and Nils Ole Tippenhauer and Elad Salomons and Avi Ostfeld and Demetrios G. Eliades and Mohsen Aghashahi and Raanju Sundararajan and Mohsen Pourahmadi and M. Katherine Banks and B. M. Brentan and Enrique Campbell and G. Lima and D. Manzi and D. Ayala-Cabrera and M. Herrera and I. Montalvo and J. Izquierdo and E. Luvizotto and Sarin E. Chandy and Amin Rasekh and Zachary A. Barker and Bruce Campbell and M. Ehsan Shafiee and Marcio Giacomoni and Nikolaos Gatsis and Ahmad Taha and Ahmed A. Abokifa and Kelsey Haddad and Cynthia S. Lo and Pratim Biswas and M. Fayzul K. Pasha and Bijay Kc and Saravanakumar Lakshmanan Somasundaram and Mashor Housh and Ziv Ohar; "The Battle Of The Attack Detection Algorithms: Disclosing Cyber Attacks On Water Distribution Networks." Journal of Water Resources Planning and Management, 144 (8), August 2018.
