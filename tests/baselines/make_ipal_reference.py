"""Write the IPAL reference outputs of tests/baselines/data/ (run by hand, not by pytest).

Needs the IPAL IDS framework (github.com/ipal-ids/ipal_ids_framework, commit 0d71866)
installed (pip install -e <clone>) and, for Autoregression, its ``ar`` package. From the
repository root:

    python3 tests/baselines/make_ipal_reference.py

It trains IPAL's ORIGINAL classes through train() on a state file of the benign training
series of tests/baselines/synthetic.py (one JSON line per row: timestamp, state,
malicious) and feeds the test series row by row to new_state_msg(), recording the
alert of every row, the features IPAL raises alerts on (raise_alert), and the CUSUM of
Autoregression and GeCo. tests/baselines/test_equivalence.py compares the port with
these outputs.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from synthetic import COLUMNS, anomalous_series, process  # noqa: E402

N_TRAIN, N_TEST, SEED_TRAIN, SEED_TEST = 3000, 2200, 1, 2
IF_SEED = 0


def write_states(path, x):
    with open(path, "w") as fd:
        for i, row in enumerate(x):
            fd.write(json.dumps({"timestamp": float(i), "state": {c: float(v) for c, v in zip(COLUMNS, row)},
                                 "malicious": False}) + "\n")


def messages(x):
    for i, row in enumerate(x):
        yield {"timestamp": float(i), "state": {c: float(v) for c, v in zip(COLUMNS, row)}, "malicious": False}


def run(cls, name, config, train_path, x_test):
    """Train IPAL's class and run it on x_test: (row alerts, feature alerts, scores)."""
    import ipal_iids.settings as settings
    settings.idss = {name: dict({"_type": name, "model-file": None}, **config)}
    ids = cls(name=name)
    ids.train(state=train_path)
    module = sys.modules[cls.__module__]
    raised = []
    module.raise_alert = lambda ids_name, point, time, reason, description: raised.append((int(time), point))
    module.withdraw_alert = lambda *args, **kwargs: None
    rows, scores = [], []
    for msg in messages(x_test):
        alert, score = ids.new_state_msg(msg)
        rows.append(bool(alert))
        scores.append(score)
    features = np.zeros((len(x_test), len(COLUMNS)), dtype=bool)
    for t, point in raised:
        features[t, COLUMNS.index(point)] = True
    return ids, np.array(rows), features, scores


def main():
    import ipal_iids.iids  # noqa: F401  (first, as the ipal-iids command: ids/ imports it back)
    import ipal_iids.settings as settings
    import sklearn
    from ids.autoregression.Autoregression import Autoregression
    from ids.classifier.IsolationForest import IsolationForest
    from ids.geco.geco import GeCo
    from ids.simple.histogram import Histogram
    from ids.simple.minmax import MinMax
    from ids.simple.steadytime import SteadyTime

    settings.logger.setLevel("ERROR")
    x_train = process(N_TRAIN, SEED_TRAIN)
    x_test, y_test = anomalous_series(N_TEST, SEED_TEST)
    out = {"x_train": x_train.astype(np.float32), "x_test": x_test.astype(np.float32), "y_test": y_test}
    meta = {"ipal_ids_framework": "0d71866", "sklearn": sklearn.__version__, "numpy": np.__version__,
            "columns": COLUMNS, "if_random_state": IF_SEED}
    features = {"features": [f"state;{c}" for c in COLUMNS]}
    with tempfile.TemporaryDirectory() as tmp:
        train_path = os.path.join(tmp, "train.state")
        write_states(train_path, x_train)
        for kind, cls, name, config in [("MINMAX", MinMax, "MinMax", features),
                                        ("HISTOGRAM", Histogram, "Histogram", features),
                                        ("STEADYTIME", SteadyTime, "SteadyTime", features),
                                        ("ISOLATIONFOREST", IsolationForest, "IsolationForest",
                                         dict(features, random_state=IF_SEED))]:
            _, rows, feats, _ = run(cls, name, config, train_path, x_test)
            out[f"{kind}/rows"] = rows
            out[f"{kind}/features"] = feats
            print(f"{kind}: {rows.sum()} alarm rows")

        ids, rows, feats, scores = run(GeCo, "GeCo", {"cpus": 1}, train_path, x_test)
        out["GECO/rows"] = rows
        out["GECO/features"] = feats
        out["GECO/cusum"] = np.array(scores, dtype=np.float64)
        meta["GECO"] = {s: {"equation": ci["equation"].name, "combination": list(ci["combination"]),
                            "parameters": [float(p) for p in ci["parameters"]], "error": float(ci["error"]),
                            "drift": float(ci["drift"]), "threshold": float(ci["threshold"])}
                        for s, ci in ids.CI.items()}
        print(f"GECO: {rows.sum()} alarm rows")

        cusum = np.zeros((len(x_test), len(COLUMNS)))
        meta["AUTOREGRESSION"] = {}
        for j, c in enumerate(COLUMNS):
            ids, rows, _, scores = run(Autoregression, "Autoregression", {"sensor": c}, train_path, x_test)
            assert not any(rows), "IPAL's Autoregression never decides"
            cusum[:, j] = scores
            meta["AUTOREGRESSION"][c] = {"AR": [float(a) for a in ids.model.AR[0]], "delta": float(ids.delta),
                                         "firstN": int(ids.settings["firstN"])}
        out["AUTOREGRESSION/cusum"] = cusum
        print("AUTOREGRESSION orders:", [len(v["AR"]) - 1 for v in meta["AUTOREGRESSION"].values()])

    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez_compressed(os.path.join(HERE, "data", "ipal_reference.npz"), **out)
    with open(os.path.join(HERE, "data", "ipal_reference.json"), "w") as fd:
        json.dump(meta, fd, indent=1)
    print("written", os.path.join(HERE, "data"))


if __name__ == "__main__":
    main()
