#!/usr/bin/env python3
"""Download and prepare HAI 21.03 (data/HAI/README.md). Run from the repository root:

    python3 data/HAI/prepare_HAI.py                  # download the 8 files, check, prepare
    python3 data/HAI/prepare_HAI.py --raw DIR        # files already downloaded into DIR

Writes data/HAI/HAI_train.csv (train1..train3 of hai-21.03, in this order) and
data/HAI/HAI_test.csv (test1..test5), keeps the downloaded files in data/HAI/raw/, and
checks that the labels of HAI_test.csv are exactly the attack table data/HAI/attacks.json.
Nothing of this is committed (.gitignore): every user downloads the data from the HAI
repository.
"""
import argparse
import csv
import gzip
import hashlib
import os
import sys
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import attack_table  # noqa: E402

COMMIT = "2a814cebc9a66b06c9e5cd545e2d72e65d383737"  # github.com/icsdataset/hai, the version checked here
URL = f"https://raw.githubusercontent.com/icsdataset/hai/{COMMIT}/hai-21.03/{{}}"
# git blob hashes of the files at COMMIT (git ls-tree): the same as `git hash-object FILE`
FILES = {
    "train1.csv.gz": "2940eeeb2018c68fc01586da77986a5771b12585",
    "train2.csv.gz": "4810e976c30ff9a15c2cadb69319bd7e9fe922e7",
    "train3.csv.gz": "207e4b9f4c157505d5cb4a66e8ebe84d03575dab",
    "test1.csv.gz": "7dee74e72e440cbf2d18fd61fc8de3a7066dda29",
    "test2.csv.gz": "bef13733742259bbd54912cde2ee6ec5fcb2fe54",
    "test3.csv.gz": "12d16f3c2d59250be667bb6a942a85137ccf35b6",
    "test4.csv.gz": "9c9c5ae3a6a0586dc8398006cc31d1023fbbbce2",
    "test5.csv.gz": "a63954461979734ca056e2f6aee3abf0397e36b4",
}
TRAIN = ["train1.csv.gz", "train2.csv.gz", "train3.csv.gz"]
TEST = ["test1.csv.gz", "test2.csv.gz", "test3.csv.gz", "test4.csv.gz", "test5.csv.gz"]


def git_blob_sha1(path):
    h = hashlib.sha1()
    h.update(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as fd:
        for chunk in iter(lambda: fd.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    for name, sha in FILES.items():
        path = os.path.join(raw_dir, name)
        if not os.path.exists(path):
            print(f"downloading {URL.format(name)}", flush=True)
            urllib.request.urlretrieve(URL.format(name), path + ".part")
            os.replace(path + ".part", path)
        got = git_blob_sha1(path)
        if got != sha:
            raise SystemExit(f"{path}: hash {got}, expected {sha} (hai-21.03 at {COMMIT[:7]}); delete it and retry")
        print(f"ok {name}")


def concatenate(raw_dir, names, out):
    """One CSV from several gzip CSVs with the same header; returns the attack labels."""
    header, labels = None, []
    with open(out, "w", newline="") as fo:
        w = csv.writer(fo)
        for name in names:
            with gzip.open(os.path.join(raw_dir, name), "rt", newline="") as fi:
                r = csv.reader(fi)
                h = next(r)
                if header is None:
                    header = h
                    w.writerow(h)
                elif h != header:
                    raise SystemExit(f"{name}: different columns from {names[0]}")
                ia = h.index("attack")
                for row in r:
                    w.writerow(row)
                    labels.append(float(row[ia]) > 0)
    print(f"wrote {out}: {len(labels)} rows, {len(header) - 5} features")
    return np.array(labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "HAI", "raw"),
                    help="folder of the hai-21.03 .csv.gz files (downloaded here if missing)")
    args = ap.parse_args()
    fetch(args.raw)
    out = os.path.join(ROOT, "data", "HAI")
    train = concatenate(args.raw, TRAIN, os.path.join(out, "HAI_train.csv"))
    if train.any():
        print("WARNING: the training files contain attack labels")
    test = concatenate(args.raw, TEST, os.path.join(out, "HAI_test.csv"))
    problems = attack_table.check("HAI", test)
    if problems:
        raise SystemExit("the labels do not match data/HAI/attacks.json: " + "; ".join(problems[:3]))
    print(f"labels = attack table: {len(attack_table.table('HAI'))} attacks. Next: data/HAI/README.md")


if __name__ == "__main__":
    main()
