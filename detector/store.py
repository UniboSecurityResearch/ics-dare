"""A trained detector as stored in its model folder, the one way every command finds it.

A model folder (``models/<run name>/``) holds one ``<TYPE>-<DATASET>[-...].json``:

* a neural detector of ``main_train.py``: the ``.json`` (hyperparameters, ``history``,
  ``best_theta``, ``best_window``, ...) and the Keras weights ``.h5`` next to it;
* an IPAL baseline of ``main_train_baseline.py`` (``baselines/``): the ``.json`` with
  the learnt state under ``"baseline"`` (and a ``.pkl`` for Isolation Forest).

``read(model_dir)`` returns everything the commands otherwise ask for one by one
(``--model-path``, ``--model-type``, ``--history``, ``--instance-threshold``,
``--detection-window``, ``--instance-score``), so that ``--model-dir`` is enough.
Files whose name starts with ``defense`` or ``calib`` (purification outputs) are not
detectors and are ignored.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

# model types of the IPAL baselines (baselines/); the neural ones are in adversarial/constants.py
BASELINE_MODELS = ("MINMAX", "HISTOGRAM", "STEADYTIME", "AUTOREGRESSION", "GECO", "ISOLATIONFOREST")


@dataclass(frozen=True)
class StoredDetector:
    model_dir: str
    name: str              # file name without extension, e.g. CNN-SWAT-CLEAN-l3-hist100-kern3-units128
    model_type: str        # AE, CNN, DNN, GRU, LSTM, LIN, ID, or a BASELINE_MODELS kind
    params: Dict[str, Any]
    json_path: str

    @property
    def is_baseline(self) -> bool:
        return "baseline" in self.params

    @property
    def model_path(self) -> str:
        """What adversarial.io_utils.load_model_adapter loads: the .h5 of a neural
        detector, the .json of a baseline."""
        return self.json_path if self.is_baseline else os.path.join(self.model_dir, self.name + ".h5")

    @property
    def history(self) -> Optional[int]:
        h = self.params.get("history")
        return None if h is None else int(h)

    @property
    def theta(self) -> Optional[float]:
        t = self.params.get("best_theta")
        return None if t is None else float(t)

    @property
    def window(self) -> int:
        return int(self.params.get("best_window") or 1)

    @property
    def instance_score(self) -> str:
        """How per-feature scores become the row score, in the names of
        adversarial.errors.instance_detection_scores: mean_mse (neural detectors) or
        max_mse (IPAL baselines: an alarm on any feature)."""
        return "max_mse" if self.params.get("instance_score") == "max" else "mean_mse"


def register_custom_layers() -> None:
    """Register the Keras layers of the detectors that have their own (STA-GNN), so that
    tf.keras.models.load_model can rebuild them from a .h5."""
    import detector.stagnn  # noqa: F401  (registers stagnn>STAGNNCore)


FOLDS_FILE = "folds.json"


def resolve_cross_fit(model_dir: str, dataset: str) -> str:
    """The model folder to use for ``dataset``. A cross-fitted family of supervised
    detectors (main_train_classifier.py) is a folder with ``folds.json``, mapping each
    test series (a TEP manipulation) to the fold that did not train on it; any other
    folder is returned as it is. A fold folder given directly is refused for a series it
    was trained on (its .json lists the held-out ones)."""
    folds = os.path.join(model_dir, FOLDS_FILE)
    name = dataset.split(":", 1)[1] if ":" in dataset else None
    if os.path.exists(folds):
        with open(folds) as fd:
            mapping = json.load(fd)["test_fold"]
        if dataset == "TEP":
            name = "cons_p2s_s1"  # TEP_test.csv
        if name not in mapping:
            raise SystemExit(f"{model_dir}: no fold holds out {dataset} ({FOLDS_FILE})")
        return os.path.join(model_dir, mapping[name])
    jsons = [j for j in glob.glob(os.path.join(model_dir, "*.json"))
             if not os.path.basename(j).startswith(("defense", "calib"))]
    if len(jsons) == 1:
        with open(jsons[0]) as fd:
            heldout = json.load(fd).get("heldout")
        if heldout is not None and (name or "cons_p2s_s1") not in heldout:
            raise SystemExit(f"{model_dir} was trained on attacks of {dataset}: use the family folder")
    return model_dir


def read(model_dir: str) -> StoredDetector:
    jsons = sorted(glob.glob(os.path.join(model_dir, "*.json")))
    jsons = [j for j in jsons if not os.path.basename(j).startswith(("defense", "calib"))]
    if len(jsons) != 1:
        raise SystemExit(f"{model_dir}: expected exactly one model .json, found {[os.path.basename(j) for j in jsons]}")
    with open(jsons[0]) as fd:
        params = json.load(fd)
    name = os.path.basename(jsons[0])[:-5]
    model_type = str(params.get("model_type") or name.split("-")[0]).upper()
    return StoredDetector(model_dir=model_dir, name=name, model_type=model_type, params=params,
                          json_path=jsons[0])


def apply_to_args(args, stored: StoredDetector, parser=None) -> None:
    """Fill the detector options of an argparse namespace from a model folder:
    model_path, model_type, history, instance_threshold (unless a percentile is asked
    for), detection_window and instance_score when they are None (the CLIs default them to
    None and to 1 / mean_mse afterwards). An option given explicitly must agree with the
    folder, except the threshold, the window and the instance score, which may be
    overridden on purpose."""
    def fail(msg):
        if parser is not None:
            parser.error(msg)
        raise SystemExit(msg)

    if getattr(args, "model_path", None) and os.path.abspath(args.model_path) != os.path.abspath(stored.model_path):
        fail(f"--model-path {args.model_path} is not the detector of --model-dir ({stored.model_path})")
    if getattr(args, "model_type", None) and args.model_type != stored.model_type:
        fail(f"--model-type {args.model_type} but --model-dir holds a {stored.model_type}")
    if getattr(args, "history", None) is not None and stored.history is not None and args.history != stored.history:
        fail(f"--history {args.history} but the detector was trained with history {stored.history}")
    args.model_path = stored.model_path
    args.model_type = stored.model_type
    if getattr(args, "history", None) is None:
        args.history = stored.history
    explicit_percentile = getattr(args, "instance_threshold_percentile", None) is not None
    if getattr(args, "instance_threshold", None) is None and not explicit_percentile:
        args.instance_threshold = stored.theta
    if getattr(args, "detection_window", None) is None:
        args.detection_window = stored.window
    if getattr(args, "instance_score", None) is None:
        args.instance_score = stored.instance_score
