#!/usr/bin/env python3
"""Download and prepare the TEP data of Fung et al. (data/TEP/README.md). Run from the
repository root:

    python3 data/TEP/prepare_TEP.py train                       # TEP_train.csv (83 MB)
    python3 data/TEP/prepare_TEP.py extract ARCHIVE             # the 286 manipulations (24 GB)
    python3 data/TEP/prepare_TEP.py extract ARCHIVE --select cons_p2s_s1 line_m2s_a3
    python3 data/TEP/prepare_TEP.py extract ARCHIVE --patterns cons --magnitudes p5s
    python3 data/TEP/prepare_TEP.py download                    # the archive itself (7 GB)

ARCHIVE is tep-manipulations.tar.gz of "Dataset of Manipulations on the Tennessee Eastman
Process" (KiltHub, doi 10.1184/R1/23805552, CC BY 4.0). `extract` writes
data/TEP/manipulations/TEP_test_<manipulation>.csv, checks that every file has the
labels of its attack (rows 10000-14000, attack_table.tep_attack), and copies cons_p2s_s1
to data/TEP/TEP_test.csv, the test file of the dataset "TEP" (threshold tuning).
Nothing of this is committed (.gitignore).
"""
import argparse
import csv
import hashlib
import io
import os
import shutil
import sys
import tarfile
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import attack_table  # noqa: E402

HERE = os.path.join(ROOT, "data", "TEP")
TRAIN_COMMIT = "91e6947b69a60b3d4c68923f26619e536e25d49b"  # github.com/pwwl/ics-anomaly-attribution
TRAIN_URL = f"https://raw.githubusercontent.com/pwwl/ics-anomaly-attribution/{TRAIN_COMMIT}/data/TEP/TEP_train.csv"
TRAIN_MD5 = "a8814764ab8ef9abebac98fb60519c77"
ARCHIVE_URL = "https://ndownloader.figshare.com/files/42047130"  # tep-manipulations.tar.gz on KiltHub
ARCHIVE_MD5 = "1d4cd965ab46b4dfd495d1e20d9e4810"  # as published by KiltHub
DEFAULT = "cons_p2s_s1"
ROWS = 96001


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fd:
        for chunk in iter(lambda: fd.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, expected_md5):
    if os.path.exists(path) and md5(path) == expected_md5:
        print(f"ok {path}")
        return
    print(f"downloading {url} -> {path}", flush=True)
    urllib.request.urlretrieve(url, path + ".part")
    got = md5(path + ".part")
    if got != expected_md5:
        raise SystemExit(f"{path}: md5 {got}, expected {expected_md5}")
    os.replace(path + ".part", path)
    print(f"ok {path}")


def labels_of(path):
    with open(path, newline="") as fd:
        r = csv.reader(fd)
        header = next(r)
        if len(header) != 54 or header[-1] != "Atk":
            raise SystemExit(f"{path}: expected 53 features and Atk, found {len(header)} columns")
        return np.array([float(row[-1]) > 0 for row in r])


def check(path, manipulation):
    y = labels_of(path)
    if len(y) != ROWS:
        raise SystemExit(f"{path}: {len(y)} rows, expected {ROWS}")
    problems = attack_table.check(f"TEP:{manipulation}", y)
    if problems:
        raise SystemExit(f"{path}: labels do not match the attack: {problems}")


def wanted(name, args):
    if args.select:
        return name in args.select
    pattern, magnitude, location = name.split("_")
    return ((not args.patterns or pattern in args.patterns) and (not args.magnitudes or magnitude in args.magnitudes)
            and (not args.locations or location in args.locations))


def extract(args):
    out = os.path.join(HERE, "manipulations")
    os.makedirs(out, exist_ok=True)
    if args.check_md5:
        got = md5(args.archive)
        if got != ARCHIVE_MD5:
            raise SystemExit(f"{args.archive}: md5 {got}, expected {ARCHIVE_MD5}")
        print("archive md5 ok")
    count = 0
    with tarfile.open(args.archive, "r|gz") as tar:  # streamed: the archive is read once
        for member in tar:
            base = os.path.basename(member.name)
            if not (member.isfile() and base.startswith("TEP_test_") and base.endswith(".csv")):
                continue
            name = base[len("TEP_test_"):-len(".csv")]
            attack_table.tep_attack(name)  # a valid manipulation name
            if not wanted(name, args):
                continue
            path = os.path.join(out, base)
            with tar.extractfile(member) as src, open(path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            check(path, name)
            count += 1
            print(f"ok {base}", flush=True)
    print(f"{count} manipulations in {out}")
    default = os.path.join(out, f"TEP_test_{DEFAULT}.csv")
    if os.path.exists(default):
        shutil.copyfile(default, os.path.join(HERE, "TEP_test.csv"))
        print(f"TEP_test.csv = {DEFAULT} (the test file of the dataset TEP)")
    elif not os.path.exists(os.path.join(HERE, "TEP_test.csv")):
        print(f"note: {DEFAULT} not extracted, so there is no TEP_test.csv (needed to train on TEP)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train", help="download TEP_train.csv from ics-anomaly-attribution")
    d = sub.add_parser("download", help="download tep-manipulations.tar.gz (7 GB) into data/TEP/")
    d.add_argument("--to", default=os.path.join(HERE, "tep-manipulations.tar.gz"))
    e = sub.add_parser("extract", help="extract and check manipulations from the archive")
    e.add_argument("archive")
    e.add_argument("--select", nargs="*", default=None, help="manipulation names, e.g. cons_p2s_s1")
    e.add_argument("--patterns", nargs="*", default=None, help="cons csum line")
    e.add_argument("--magnitudes", nargs="*", default=None, help="p2s m2s p3s p5s")
    e.add_argument("--locations", nargs="*", default=None, help="s1 ... s40, a1 ... a11")
    e.add_argument("--check-md5", action="store_true", help="also check the archive (reads 7 GB once more)")
    args = ap.parse_args()
    os.makedirs(HERE, exist_ok=True)
    if args.cmd == "train":
        download(TRAIN_URL, os.path.join(HERE, "TEP_train.csv"), TRAIN_MD5)
    elif args.cmd == "download":
        download(ARCHIVE_URL, args.to, ARCHIVE_MD5)
    else:
        extract(args)


if __name__ == "__main__":
    main()
