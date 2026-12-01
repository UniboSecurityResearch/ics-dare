"""

   Copyright 2020 Lujo Bauer, Clement Fung

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

"""

import pdb
import pickle
import pandas as pd 
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import splits

# Datasets (data/README.md says how to obtain each one). A test dataset that shares the
# training file of another one also shares its scaler (base_dataset):
#   BATADAL-2, BATADAL-2-WB   BATADAL's attacks 8-14, and the same series concealed by the
#                             white-box attack of Erba et al. (training file of BATADAL)
#   TEP:<manipulation>        one of the 286 TEP manipulations of Fung et al.
#                             (data/TEP/manipulations/TEP_test_<manipulation>.csv); "TEP"
#                             alone is TEP_test.csv, a copy of TEP:cons_p2s_s1
TRAIN_DATASETS = ['BATADAL', 'SWAT', 'SWAT-CLEAN', 'WADI', 'WADI-CLEAN', 'HAI', 'TEP']
TEST_ONLY_DATASETS = ['BATADAL-2', 'BATADAL-2-WB']

# The 53 TEP features in the column order of the simulator's CSV files (41 measurements,
# then 12 manipulated variables). The files repeat some names (A Feed, E Feed, A and C
# Feed are both a measurement and a manipulated variable); the loader renames the
# manipulated variables as in the simulator's process_matlab_TEP.py ("... (MV)").
TEP_COLUMNS = [
    'A Feed', 'D Feed', 'E Feed', 'A and C Feed', 'Recycle Flow', 'Reactor Feed Rate', 'Reactor Pressure',
    'Reactor Level', 'Reactor Temperature', 'Purge Rate', 'Product Sep Temp', 'Product Sep Level',
    'Product Sep Pressure', 'Product Sep Underflow', 'Stripper Level', 'Stripper Pressure', 'Stripper Underflow',
    'Stripper Temp', 'Stripper Steam Flow', 'Compressor Work', 'Reactor Coolant Temp', 'Separator Coolant Temp',
    'Comp A to Reactor', 'Comp B to Reactor', 'Comp C to Reactor', 'Comp D to Reactor', 'Comp E to Reactor',
    'Comp F to Reactor', 'Comp A in Purge', 'Comp B in Purge', 'Comp C in Purge', 'Comp D in Purge',
    'Comp E in Purge', 'Comp F in Purge', 'Comp G in Purge', 'Comp H in Purge', 'Comp D in Product',
    'Comp E in Product', 'Comp F in Product', 'Comp G in Product', 'Comp H in Product',
    'D Feed (MV)', 'E Feed (MV)', 'A Feed (MV)', 'A and C Feed (MV)', 'Recycle (MV)', 'Purge (MV)',
    'Separator (MV)', 'Stripper (MV)', 'Steam (MV)', 'Reactor Coolant (MV)', 'Condenser Coolant (MV)',
    'Agitator (MV)']
TEP_DEFAULT_MANIPULATION = 'cons_p2s_s1'
HAI_NON_FEATURES = ['time', 'attack', 'attack_P1', 'attack_P2', 'attack_P3']


def base_dataset(dataset_name):
    """The dataset whose training file and scaler ``dataset_name`` uses."""
    if dataset_name.startswith('TEP:'):
        return 'TEP'
    if dataset_name in TEST_ONLY_DATASETS:
        return 'BATADAL'
    return dataset_name


def is_dataset(dataset_name):
    return dataset_name in TRAIN_DATASETS or dataset_name in TEST_ONLY_DATASETS or (
        dataset_name.startswith('TEP:') and len(dataset_name) > 4)


def dataset_arg(value):
    """argparse type for --dataset: a known dataset name (see TRAIN_DATASETS, TEST_ONLY_DATASETS, TEP:<manipulation>)."""
    import argparse
    if not is_dataset(value):
        raise argparse.ArgumentTypeError(
            f"unknown dataset {value!r}: {', '.join(TRAIN_DATASETS + TEST_ONLY_DATASETS)} or TEP:<manipulation>")
    return value


def _read(path, dataset_name, **kw):
    try:
        return pd.read_csv(path, **kw)
    except FileNotFoundError:
        raise SystemExit(f"Unable to find {path}. Obtain and prepare {dataset_name} first: data/README.md.")


def _tep_frame(path, dataset_name, with_label):
    df = _read(path, dataset_name)
    expected = len(TEP_COLUMNS) + (1 if with_label else 0)
    if df.shape[1] != expected:
        raise SystemExit(f"{path}: {df.shape[1]} columns, expected {expected} (53 TEP features{' and Atk' if with_label else ''})")
    df.columns = TEP_COLUMNS + (['Atk'] if with_label else [])
    return df

def load_train_data(dataset_name, scaler=None, train_shuffle=True, no_transform=False, verbose=False):

    if verbose:
        print('Loading {} train data...'.format(dataset_name))

    if scaler is None:
        if verbose:
            print("No scaler provided. Using default sklearn.preprocessing.StandardScaler")
        scaler = StandardScaler()

    dataset_name = base_dataset(dataset_name)  # BATADAL-2 / TEP:<m> train on BATADAL / TEP

    if dataset_name  == 'BATADAL':
        try:
            df_train = pd.read_csv("data/" + dataset_name + "/train_dataset.csv", parse_dates = ['DATETIME'], dayfirst=True)
        except FileNotFoundError:
            raise SystemExit("Unable to find BATADAL train dataset. Did you unpack BATADAL.tar.gz?")
        sensor_cols = [col for col in df_train.columns if col not in ['Unnamed: 0', 'DATETIME', 'ATT_FLAG']]
    
    elif dataset_name == 'SWAT':
        try:
            df_train = pd.read_csv("data/" + dataset_name + "/SWATv0_train.csv", dayfirst=True)
        except FileNotFoundError:
            raise SystemExit("Unable to find SWAT train dataset. Did you request the dataset and process it?")
        sensor_cols = [col for col in df_train.columns if col not in ['Timestamp', 'Normal/Attack']]
    
    elif dataset_name == 'SWAT-CLEAN':
        try: 
            df_train = pd.read_csv("data/SWAT/SWATv0_train.csv")
        except FileNotFoundError:
            raise SystemExit("Unable to find SWAT train dataset. Did you request the dataset and process it?")
        remove_list = ['Timestamp', 'Normal/Attack', 'P202', 'P401', 'P404', 'P502', 'P601', 'P603']
        ks_columns = ['AIT201', 'AIT202', 'AIT203', 'P201', 'P205', 'AIT401', 'AIT402', 'AIT501', 'AIT502', 'AIT503', 'PIT502']
        sensor_cols = [col for col in df_train.columns if col not in (remove_list + ks_columns)]
        target_col = 'Normal/Attack'

    elif dataset_name == 'WADI':
        try:
            df_train = pd.read_csv("data/" + dataset_name + "/WADI_train.csv")
        except FileNotFoundError:
            raise SystemExit("Unable to find WADI train dataset. Did you request the dataset and process it?")
        remove_list = ['Row', 'Date', 'Time', 'Attack', '2B_AIT_002_PV', '2_LS_001_AL', '2_LS_002_AL', '2_P_001_STATUS', '2_P_002_STATUS']
        sensor_cols = [col for col in df_train.columns if col not in remove_list]

    elif dataset_name == 'WADI-CLEAN':
        try:
            df_train = pd.read_csv("data/WADI/WADI_train.csv")
        except FileNotFoundError:
            raise SystemExit("Unable to find WADI train dataset. Did you request the dataset and process it?")
        remove_list = ['Row', 'Date', 'Time', 'Attack', '2B_AIT_002_PV', '2_LS_001_AL', '2_LS_002_AL', '2_P_001_STATUS', '2_P_002_STATUS']
        ks_columns = ['1_AIT_001_PV', '1_AIT_004_PV', '1_AIT_005_PV', '2_FIC_101_SP', '2_LT_001_PV', '2A_AIT_001_PV', '2A_AIT_003_PV', 
            '2A_AIT_004_PV', '2B_AIT_001_PV', '2B_AIT_004_PV', '3_AIT_002_PV', '3_AIT_005_PV']
        sensor_cols = [col for col in df_train.columns if col not in (remove_list + ks_columns)]

    elif dataset_name == 'HAI':
        df_train = _read("data/HAI/HAI_train.csv", dataset_name)
        sensor_cols = [col for col in df_train.columns if col not in HAI_NON_FEATURES]

    elif dataset_name == 'TEP':
        df_train = _tep_frame("data/TEP/TEP_train.csv", dataset_name, with_label=False)
        sensor_cols = list(TEP_COLUMNS)

    else:
        raise SystemExit(f"Cannot find dataset name: {dataset_name}.")

    # scale sensor data
    if no_transform:
        X = pd.DataFrame(index = df_train.index, columns = sensor_cols, data = df_train[sensor_cols].values)
    else:
        X_prescaled = df_train[sensor_cols].values
        X = pd.DataFrame(index = df_train.index, columns = sensor_cols, data = scaler.fit_transform(X_prescaled))

        # Need fitted scaler for future attack/test data        
        pickle.dump(scaler, open(f'models/{dataset_name}_scaler.pkl', 'wb'))
        if verbose:
            print('Saved scaler parameters to {}.'.format('scaler.pkl'))

    return X.values, sensor_cols

def load_test_data(dataset_name, scaler=None, no_transform=False, verbose=False):

    if verbose:
        print('Loading {} test data...'.format(dataset_name))

    if scaler is None:
        if verbose:
            print('No scaler provided, trying to load from models directory...')
        scaler = pickle.load(open(f'models/{base_dataset(dataset_name)}_scaler.pkl', "rb"))
        print('Successful.')

    if dataset_name  == 'BATADAL':
        try:
            df_test = pd.read_csv("data/" + dataset_name + "/test_dataset_1.csv", parse_dates = ['DATETIME'], dayfirst=True)
        except FileNotFoundError:
            raise SystemExit("Unable to find BATADAL test dataset. Did you unpack BATADAL.tar.gz?")
        sensor_cols = [col for col in df_test.columns if col not in ['Unnamed: 0', 'DATETIME', 'ATT_FLAG']]
        target_col = 'ATT_FLAG'

    elif dataset_name == 'SWAT':
        try:
            df_test = pd.read_csv("data/" + dataset_name + "/SWATv0_test.csv")
        except FileNotFoundError:
            raise SystemExit("Unable to find SWAT test dataset. Did you request the dataset and process it?")
        sensor_cols = [col for col in df_test.columns if col not in ['Timestamp', 'Normal/Attack']]
        target_col = 'Normal/Attack'

    elif dataset_name == 'SWAT-CLEAN':
        try:
            df_test = pd.read_csv("data/SWAT/SWATv0_test.csv")
        except FileNotFoundError:
            raise SystemExit("Unable to find SWAT test dataset. Did you request the dataset and process it?")
        remove_list = ['Timestamp', 'Normal/Attack', 'P202', 'P401', 'P404', 'P502', 'P601', 'P603']
        ks_columns = ['AIT201', 'AIT202', 'AIT203', 'P201', 'P205', 'AIT401', 'AIT402', 'AIT501', 'AIT502', 'AIT503', 'PIT502']
        sensor_cols = [col for col in df_test.columns if col not in (remove_list + ks_columns)]
        target_col = 'Normal/Attack'

    elif dataset_name == 'WADI':
        try:
            df_test = pd.read_csv("data/" + dataset_name + "/WADI_test.csv")
        except FileNotFoundError:
            raise SystemExit("Unable to find WADI test dataset. Did you request the dataset and process it?")
        remove_list = ['Row', 'Date', 'Time', 'Attack', '2B_AIT_002_PV', '2_LS_001_AL', '2_LS_002_AL', '2_P_001_STATUS', '2_P_002_STATUS']
        sensor_cols = [col for col in df_test.columns if col not in remove_list]
        target_col = 'Attack'

    elif dataset_name == 'WADI-CLEAN':
        try:
            df_test = pd.read_csv("data/WADI/WADI_test.csv")
        except FileNotFoundError:
            raise SystemExit("Unable to find WADI test dataset. Did you request the dataset and process it?")
        remove_list = ['Row', 'Date', 'Time', 'Attack', '2B_AIT_002_PV', '2_LS_001_AL', '2_LS_002_AL', '2_P_001_STATUS', '2_P_002_STATUS']
        ks_columns = ['1_AIT_001_PV', '1_AIT_004_PV', '1_AIT_005_PV', '2_FIC_101_SP', '2_LT_001_PV', '2A_AIT_001_PV', '2A_AIT_003_PV', 
            '2A_AIT_004_PV', '2B_AIT_001_PV', '2B_AIT_004_PV', '3_AIT_002_PV', '3_AIT_005_PV']
        sensor_cols = [col for col in df_test.columns if col not in (remove_list + ks_columns)]
        target_col = 'Attack'

    elif dataset_name in TEST_ONLY_DATASETS:  # BATADAL-2, BATADAL-2-WB
        df_test = _read(splits.test_file(dataset_name), dataset_name)
        sensor_cols = [col for col in df_test.columns if col not in ['Unnamed: 0', 'DATETIME', 'ATT_FLAG']]
        target_col = 'ATT_FLAG'

    elif dataset_name == 'HAI':
        df_test = _read(splits.test_file(dataset_name), dataset_name)
        sensor_cols = [col for col in df_test.columns if col not in HAI_NON_FEATURES]
        target_col = 'attack'

    elif dataset_name == 'TEP' or dataset_name.startswith('TEP:'):
        df_test = _tep_frame(splits.test_file(dataset_name), dataset_name, with_label=True)
        sensor_cols = list(TEP_COLUMNS)
        target_col = 'Atk'

    else:
        raise SystemExit(f"Cannot find dataset name: {dataset_name}.")

    # scale sensor data
    if no_transform:
        Xtest = pd.DataFrame(index = df_test.index, columns = sensor_cols, data = df_test[sensor_cols])
    else:
        Xtest = pd.DataFrame(index = df_test.index, columns = sensor_cols, data = scaler.transform(df_test[sensor_cols]))
    
    Ytest = df_test[target_col]

    return Xtest.values, Ytest.values, Xtest.columns
