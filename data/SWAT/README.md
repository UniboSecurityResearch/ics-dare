This dataset contains processing for a 6 stage water treatment process, collected from a water plant testbed in Singapore.
After processing: 51 sensors and actuators (34 in `SWAT-CLEAN`) and 32 labelled attack
runs covering 33 documented attacks (`attacks.json`, read by `attack_table.py`).

Request and download the SWAT dataset from: 
https://www.sutd.edu.sg/itrust/request-for-datasets/ (form with an institutional e-mail address;
procedure and terms in `../README.md`)

- This code is currently only based on the first SWAT dataset (SWaT.A1 & A2_Dec 2015).
- From the first SWAT dataset, access the `Physical` directory and find the following two files:
    - `SWaT_Dataset_Normal_v1.xlsx` and `SWaT_Dataset_Attack_v0.xlsx`
- Save these files in this directory as CSV (comma-delimited) files named `SWaT_Dataset_Normal_v1.csv` and `SWaT_Dataset_Attack_v0.csv` respectively.
- Run both scripts **from this folder** (they read and write the CSV files next to them). Before processing the dataset, run `hash_SWaT.py`, which will generate a hash value for each CSV file and compare it to an expected value:
```sh
cd data/SWAT
python3 hash_SWaT.py
```
- If the hashes do not match, `process_SWaT.py` will not function properly, and we request you submit an Issue on GitHub so that the script can be updated to reflect the dataset changes.
- Otherwise, proceed to run `process_SWaT.py`, which will relabel the files as training/test CSVs (`SWATv0_train.csv`, `SWATv0_test.csv`):
```sh
python3 process_SWaT.py
cd ../..
python3 -m pytest tests/test_attack_table.py   # the attack table matches these labels
```