"""Loading helpers shared by the purification entrypoints (nothing is ever written
to models/ or to the scaler file)."""

from __future__ import annotations

import glob
import json
import os
import subprocess
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf

from adversarial.io_utils import load_scaler
from data_loader import load_test_data, load_train_data

# Threshold grids. "train" is the grid of the SWAT-CLEAN training runs
# (slurm/swat_chrono_seeds.sbatch, tools/retune_thresholds.TRAIN_*), "repo" the default grid of
# main_train.py, "wide" their union (tools/retune_thresholds.WIDE_*).
GRIDS = {
    "train": ([0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999], [1, 3, 5, 10, 20, 30]),
    "repo": ([0.95, 0.96, 0.97, 0.98, 0.99, 0.991, 0.992, 0.993, 0.994, 0.995, 0.996, 0.997,
              0.998, 0.999, 0.9995, 0.99995], [1, 3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]),
}
GRIDS["wide"] = (sorted(set(GRIDS["train"][0]) | set(GRIDS["repo"][0])),
                 sorted(set(GRIDS["train"][1]) | set(GRIDS["repo"][1])))


def git_state() -> dict:
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    return dict(commit=run("git", "rev-parse", "HEAD"),
                dirty=bool(run("git", "status", "--porcelain", "--untracked-files=no")))


def load_params(model_dir: str):
    """The stored training record (<model>.json) of a detector, without loading the model."""
    jsons = sorted(glob.glob(os.path.join(model_dir, "*.json")))
    jsons = [j for j in jsons if not os.path.basename(j).startswith(("defense", "calib"))]
    if len(jsons) != 1:
        raise SystemExit(f"{model_dir}: expected exactly one model .json, found {jsons}")
    with open(jsons[0]) as fd:
        return json.load(fd)


def load_detector(model_dir: str, allow_baseline: bool = False):
    """(model, model_type, history, params, name) of the detector in ``model_dir``
    (detector/store.py). The model is the Keras model of a neural detector; an IPAL
    baseline (baselines/) is returned only with ``allow_baseline`` (attribution), since
    purification needs a differentiable detector."""
    from detector.store import read
    stored = read(model_dir)
    if stored.is_baseline:
        if not allow_baseline:
            raise SystemExit(f"{model_dir}: {stored.model_type} is an IPAL baseline, not differentiable; this "
                             "command needs a neural detector of main_train.py")
        from baselines import load_baseline
        return load_baseline(stored.json_path[:-5]), stored.model_type, stored.history, stored.params, stored.name
    from detector.store import register_custom_layers
    register_custom_layers()
    model = tf.keras.models.load_model(stored.model_path, compile=False)
    model.trainable = False
    history = stored.params.get("history")
    return model, stored.model_type, (int(history) if history else None), stored.params, stored.name


def load_data(dataset: str):
    """Standardised train/test data with the SAVED scaler, in float64 like main_train
    (whose fit_transform on the same file gives the same matrix; tools/retune_thresholds.py
    checks the saved scaler against a fresh fit)."""
    scaler = load_scaler(dataset)
    raw, cols = load_train_data(dataset, no_transform=True)  # writes nothing
    cols = [str(c) for c in cols]
    x_train = scaler.transform(np.asarray(raw)).astype(np.float64)
    x_test, y_test, test_cols = load_test_data(dataset, scaler=scaler)
    if [str(c) for c in test_cols] != cols:
        raise SystemExit("training and test columns differ")
    return x_train, np.asarray(x_test, dtype=np.float64), np.asarray(y_test), cols


def load_purifier(diffusion_dir: Optional[str], t_star: int, n_steps: int, sampler: str, keep_channels=None):
    from .purifier import Purifier
    if t_star == 0:
        return Purifier(None, 0, 0, sampler), None
    from .denoiser import load_denoiser
    if not diffusion_dir:
        raise SystemExit("--diffusion is required for t* > 0")
    model, config = load_denoiser(diffusion_dir)
    return Purifier(model, t_star, n_steps, sampler, keep_channels=keep_channels), config


_MODEL_CACHE: dict = {}


def _cached(kind: str, directory: str, loader):
    key = (kind, str(directory))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = loader(directory)
    return _MODEL_CACHE[key]


def training_range(x_train: np.ndarray) -> np.ndarray:
    """Per-feature range of the (standardised) training rows: the unit of the budgets
    and of the quantize / bounded purifiers."""
    return np.asarray(x_train.max(axis=0) - x_train.min(axis=0), dtype=np.float64)


def purifier_from_spec(kind: str, level: float, *, diffusion: Optional[str] = None,
                       purifier_model: Optional[str] = None, steps: int = 10, sampler: str = "ddpm",
                       options: Optional[dict] = None, keep_channels=None, x_train=None, cols=None):
    """Any purifier of purification.purifiers (DiffPure included) from its specification."""
    from .purifiers import DIFFUSION_KINDS, WINDOW_MODEL_KINDS, build_purifier, feature_groups
    denoiser = window_model = groups = None
    if level > 0 and kind == "stageimpute":
        if cols is None:
            raise SystemExit("the stageimpute purifier needs the feature names")
        try:
            groups = feature_groups(cols, str((options or {}).get("groups", "stage")))
        except (ValueError, OSError) as e:
            raise SystemExit(f"stageimpute: {e}")
    if level > 0 and kind in DIFFUSION_KINDS:
        if not diffusion:
            raise SystemExit(f"--diffusion is required for the {kind} purifier")
        from .denoiser import load_denoiser
        denoiser = _cached("denoiser", diffusion, load_denoiser)[0]
    if level > 0 and kind in WINDOW_MODEL_KINDS:
        if not purifier_model:
            raise SystemExit(f"--purifier-model (main_train_purifier.py --kind {kind}) is required")
        from .window_models import load_window_model
        window_model, cfg = _cached("window", purifier_model, load_window_model)
        if cfg.get("kind") != kind:
            raise SystemExit(f"{purifier_model} was trained for {cfg.get('kind')}, not {kind}")
    feat_range = training_range(x_train) if (kind in ("quantize", "bounded") and level > 0) else None
    if feat_range is None and kind in ("quantize", "bounded") and level > 0:
        raise SystemExit(f"the {kind} purifier needs the training rows")
    return build_purifier(kind, level, denoiser=denoiser, window_model=window_model, feat_range=feat_range,
                          keep_channels=keep_channels, steps=steps, sampler=sampler, options=options,
                          groups=groups)


def purifier_for_defense(dfn: dict, cols, x_train=None):
    """The purifier of a defense_*.json record written by calibrate (every kind)."""
    from adversarial.targets import actuator_indices
    kind = dfn.get("purifier_kind", "diffpure")
    level = float(dfn["t_star"]) if kind == "diffpure" else float(dfn["level"])
    keep = actuator_indices(cols) if dfn.get("keep_actuators") else None
    return purifier_from_spec(kind, level, diffusion=dfn.get("diffusion"), purifier_model=dfn.get("purifier_model"),
                              steps=int(dfn.get("steps", 10)), sampler=dfn.get("sampler", "ddpm"),
                              options=dfn.get("purifier_options"), keep_channels=keep, x_train=x_train,
                              cols=cols)


def data_digest(dataset: str) -> dict:
    """SHA-256 of the raw (unscaled) feature matrices and labels as the repository
    loads them: identical digests mean identical data, whatever the CSV line endings."""
    import hashlib
    raw, _ = load_train_data(dataset, no_transform=True)
    xt, yt, _ = load_test_data(dataset, scaler=load_scaler(dataset), no_transform=True)
    h = lambda a: hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()
    return dict(train=h(raw), test=h(xt), labels=h(np.asarray(yt).astype(float)))


def check_data_digests(dataset: str, expected) -> None:
    """Exit with code 5 unless the data have the expected digests (train, test, labels)."""
    import sys
    digest = data_digest(dataset)
    expected = dict(zip(("train", "test", "labels"), expected))
    for k in expected:
        print(f"data digest {k}: {digest[k]} ({'OK' if digest[k] == expected[k] else 'MISMATCH'})", flush=True)
    if digest != expected:
        print("ERROR: the data differ from the expected ones", flush=True)
        sys.exit(5)
