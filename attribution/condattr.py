# Follows the estimator, the retrieval and the anomaly wrapper of CondAttr
# (https://github.com/dfki-av/Conditional-Attribution-for-Root-Cause-Analysis-in-Time-Series-Anomaly-Detection,
# commit 31e811e: explainability/estimators.py, retrieval/neighbors.py, experiment/pipeline.py,
# models/base_vae.py), Copyright (c) 2026 Augmented Vision, MIT License (attribution/README.md).
"""Conditional attribution (Mishra, Patil, Schockaert, Stricker, Rambach, "Conditional
Attribution for Root Cause Analysis in Time-Series Anomaly Detection", ECML PKDD 2026).
Its detector, a temporal VAE, is detector/timevae.py.

The method (CONDATTR in main_attribution.py): ShaTS's Shapley estimator
(attribution/shats.py) with, as the background of each explained window, the K = 3
benign windows nearest to it in a learnt representation, so that a feature absent from a
coalition takes the values it has in similar normal operating states; m = 5 coalitions
per group and size, negative values set to 0 (their code). The representation:

  vae   z_mean of a temporal VAE (their default). For CondAttr's own detector (TVAE) its
        encoder, as in their pipeline; for any other detector a VAE of the same
        architecture trained on that detector's benign contexts and cached under
        models/condattr/ (the TEP manipulations share one per window length);
  umap  10-d UMAP of the flattened windows (n_neighbors 30, min_dist 0.1, seed 42);
  raw   the flattened window.

The explained output is the anomaly probability p = sigmoid(5 (score - theta)) of
their wrapper (models/base_vae.py, VAEWrapperTorch), theta the detector's threshold, or
a classifier's own probability; a forecaster's groups span its input window and observed
row (attribution/shats.py).

Not fixed by the paper, chosen here: the bank of benign windows (training windows every
``stride`` rows, at most ``bank``); the VAE training of the retrieval (Adam, batch 512,
up to 300 epochs, early stopping on 10 % of the bank, patience 20).
"""
from __future__ import annotations

import os
import pickle
from typing import Optional

import numpy as np


def anomaly_probability(scores: np.ndarray, theta: float, sharpness: float = 5.0) -> np.ndarray:
    """CondAttr's wrapper of a score detector: sigmoid(sharpness (score - theta))."""
    z = np.clip(sharpness * (np.asarray(scores, dtype=np.float64) - float(theta)), -60, 60)
    return 1.0 / (1.0 + np.exp(-z))


def bank_windows(explainer, x_train: np.ndarray, stride: int = 10, bank: int = 20000) -> np.ndarray:
    """Benign contexts of the whole training file every ``stride`` rows, at most ``bank``."""
    rows = np.arange(explainer.first_row, len(x_train), max(1, int(stride)), dtype=np.int64)
    if len(rows) > bank:
        rows = rows[np.linspace(0, len(rows) - 1, num=bank).astype(np.int64)]
    return explainer.contexts(x_train, rows)


class Retriever:
    """CondAttr's support: the K benign contexts nearest to a context in a representation
    (module docstring), Euclidean distance. ``encoder`` (a Keras model, window -> z_mean or
    [z_mean, z_log_var]) is used as the vae representation when given."""

    def __init__(self, bank: np.ndarray, mode: str = "vae", cache: Optional[str] = None, seed: int = 42,
                 epochs: int = 300, verbose: bool = True, encoder=None):
        self.bank = np.asarray(bank, dtype=np.float32)
        self.mode = mode
        flat = self.bank.reshape(len(self.bank), -1)
        if mode == "raw":
            self.encode = lambda w: np.asarray(w, np.float32).reshape(len(w), -1)
        elif mode == "umap":
            path = cache and os.path.join(cache, "umap.pkl")
            if path and os.path.exists(path):
                with open(path, "rb") as fd:
                    reducer = pickle.load(fd)
            else:
                import umap
                reducer = umap.UMAP(n_neighbors=30, n_components=10, min_dist=0.1, random_state=seed).fit(flat)
                if path:
                    os.makedirs(cache, exist_ok=True)
                    with open(path, "wb") as fd:
                        pickle.dump(reducer, fd)
            self.encode = lambda w: reducer.transform(np.asarray(w, np.float32).reshape(len(w), -1))
        elif mode == "vae":
            if encoder is None:
                encoder = self._vae_encoder(cache, seed, epochs, verbose)

            def encode(w):
                out = encoder.predict(np.asarray(w, np.float32), batch_size=2048, verbose=0)
                return out[0] if isinstance(out, (list, tuple)) else out
            self.encode = encode
        else:
            raise ValueError(f"unknown CondAttr representation {mode!r} (vae, umap, raw)")
        self.codes = np.asarray(self.encode(self.bank), dtype=np.float32)

    def _vae_encoder(self, cache, seed, epochs, verbose):
        import tensorflow as tf
        from detector.timevae import build_time_vae, fit_vae
        path = cache and os.path.join(cache, "vae_encoder.keras")
        if path and os.path.exists(path):
            return tf.keras.models.load_model(path, safe_mode=False)
        tf.keras.utils.set_random_seed(seed)
        encoder, decoder, _ = build_time_vae(self.bank.shape[1], self.bank.shape[2])
        order = np.random.default_rng(seed).permutation(len(self.bank))
        n_val = max(1, len(order) // 10)
        fit_vae(encoder, decoder, self.bank[order[n_val:]], self.bank[order[:n_val]], epochs=epochs, batch=512,
                patience=20, seed=seed, verbose=int(verbose))
        if path:
            os.makedirs(cache, exist_ok=True)
            encoder.save(path)
        return encoder

    def nearest(self, window: np.ndarray, k: int = 3) -> np.ndarray:
        q = np.asarray(self.encode(np.asarray(window)[None]), dtype=np.float32)[0]
        d = np.sum((self.codes - q) ** 2, axis=1)
        return self.bank[np.argsort(d, kind="stable")[:k]]


def detector_encoder(explainer):
    """The encoder of CondAttr's own detector (a TVAE), else None."""
    if explainer.model_type != "TVAE":
        return None
    try:
        return explainer.model.get_layer("encoder")
    except ValueError:
        return None


def explain(explainer, inp: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """CONDATTR: (n, d), support = the ``explainer.condattr_k`` nearest benign contexts."""
    from .shats import context_shapley
    if explainer.retriever is None:
        raise ValueError("CONDATTR needs a retriever of benign windows (attribution.condattr.setup)")
    return context_shapley(explainer, inp, observed, lambda c: explainer.retriever.nearest(c, explainer.condattr_k), 5)


def setup(explainer, x_train: np.ndarray, dataset: str, representation: str = "vae", k: int = 3,
          stride: int = 10, bank: int = 20000, cache_root: str = "models/condattr", seed: int = 42) -> None:
    """Give ``explainer`` CondAttr's retriever (its representation cached under
    ``cache_root`` per dataset, context length and settings)."""
    windows = bank_windows(explainer, x_train, stride, bank)
    own = detector_encoder(explainer) if representation == "vae" else None
    cache = None
    if representation != "raw" and own is None:
        base = str(dataset).split(":")[0]
        cache = os.path.join(cache_root, f"{base}_ctx{windows.shape[1]}_d{x_train.shape[1]}_{representation}"
                                         f"_stride{stride}_bank{bank}_seed{seed}")
    explainer.retriever = Retriever(windows, representation, cache=cache, seed=seed, encoder=own)
    explainer.condattr_k = int(k)
