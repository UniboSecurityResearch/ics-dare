# The architecture and the loss are ported to Keras from CondAttr
# (https://github.com/dfki-av/Conditional-Attribution-for-Root-Cause-Analysis-in-Time-Series-Anomaly-Detection,
# commit 31e811e, models/time_vae.py and models/base_vae.py, after TimeVAE of Desai et al.),
# Copyright (c) 2026 Augmented Vision, MIT License (attribution/README.md).
"""The detector of CondAttr (Mishra et al., ECML PKDD 2026): a temporal VAE that
reconstructs a window of ``history + 1`` rows, the scored row being its last one.

Architecture (their config/experiment.yaml): encoder of three Conv1D (50, 100, 200
filters, kernel 3, stride 2, ReLU) to an 8-d latent; decoder = a level (two dense layers,
repeated over time) plus a residual branch (dense, Conv1DTranspose 100, 50, d, flatten,
dense), no trend or seasonal terms. Loss: 3 x (sum of squared errors + the squared
error of the per-time-step mean over features) + KL. Training windows every ``stride``
rows (theirs: 50, i.e. disjoint windows of 50), batch 512, Adam, up to 300 epochs.

Anomaly score of a row: the reconstruction error of the window ending at it, from the
latent mean (their evaluation: decoder(z_mean), sum of squared errors over the window).
Here, like every detector of the repository, the per-feature errors are averaged over
the window rows and the score is their mean over the features: the same ranking and
detections as their sum, divided by (history + 1) d.

Differences: the data are standardised like the rest of the repository (theirs:
min-max); the threshold is the repository's (main_train.py grid search, or Fung et al.'s
percentile in main_attribution.py), not the ROC/Youden threshold on labelled attacks of
their code; early stopping on the chronological validation part (patience 20) instead
of their fixed epochs.

The Keras model saved in the .h5 maps a window (n, L, d) to its deterministic
reconstruction (n, L, d); its sub-model "encoder" gives [z_mean, z_log_var]
(attribution/condattr.py retrieves CondAttr's nearest benign windows with it).
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from .detector import ICSDetector


def build_time_vae(seq_len: int, feat_dim: int, hidden=(50, 100, 200), latent: int = 8):
    """(encoder: window -> [z_mean, z_log_var], decoder: z -> window, model: window ->
    decoder(z_mean)), all functional Keras models of standard layers."""
    L = tf.keras.layers
    inp = tf.keras.Input((seq_len, feat_dim), name="window")
    h = inp
    for f in hidden:
        h = L.Conv1D(f, 3, strides=2, padding="same", activation="relu")(h)
    steps = int(h.shape[1])
    h = L.Flatten()(h)
    encoder = tf.keras.Model(inp, [L.Dense(latent, name="z_mean")(h), L.Dense(latent, name="z_log_var")(h)],
                             name="encoder")

    z_in = tf.keras.Input((latent,), name="z")
    level = L.Dense(feat_dim, activation="relu")(z_in)
    level = L.RepeatVector(seq_len)(L.Dense(feat_dim)(level))
    r = L.Dense(steps * hidden[-1], activation="relu")(z_in)
    r = L.Reshape((steps, hidden[-1]))(r)
    for f in list(reversed(hidden[:-1])) + [feat_dim]:
        r = L.Conv1DTranspose(f, 3, strides=2, padding="same", activation="relu")(r)
    r = L.Dense(seq_len * feat_dim)(L.Flatten()(r))
    r = L.Reshape((seq_len, feat_dim))(r)
    decoder = tf.keras.Model(z_in, L.Add()([level, r]), name="decoder")

    x = tf.keras.Input((seq_len, feat_dim), name="input")
    model = tf.keras.Model(x, decoder(encoder(x)[0]), name="temporal_vae")
    return encoder, decoder, model


def vae_loss(x, rec, mu, logvar, rec_weight: float = 3.0):
    """CondAttr's loss (base_vae.py), averaged over the batch."""
    err = tf.reduce_sum(tf.square(x - rec), axis=[1, 2])
    err += tf.reduce_sum(tf.square(tf.reduce_mean(x, axis=2) - tf.reduce_mean(rec, axis=2)), axis=1)
    kl = -0.5 * tf.reduce_sum(1 + logvar - tf.square(mu) - tf.exp(logvar), axis=1)
    return tf.reduce_mean(rec_weight * err + kl)


def fit_vae(encoder, decoder, train: np.ndarray, val: np.ndarray, epochs: int = 300, batch: int = 512,
            patience: int = 20, rec_weight: float = 3.0, lr: float = 1e-3, seed: int = 0, verbose: int = 1):
    """Adam on the VAE loss with the reparameterisation trick; early stopping on ``val``
    (best weights restored). Returns the loss history [(train, val)]."""
    opt = tf.keras.optimizers.Adam(lr)
    variables = encoder.trainable_variables + decoder.trainable_variables
    gen = tf.random.Generator.from_seed(seed)

    @tf.function(reduce_retracing=True)
    def step(x):
        with tf.GradientTape() as tape:
            mu, logvar = encoder(x, training=True)
            z = mu + tf.exp(0.5 * logvar) * gen.normal(tf.shape(mu))
            loss = vae_loss(x, decoder(z, training=True), mu, logvar, rec_weight)
        opt.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss

    @tf.function(reduce_retracing=True)
    def evaluate(x):
        mu, logvar = encoder(x, training=False)
        return vae_loss(x, decoder(mu, training=False), mu, logvar, rec_weight)

    rng = np.random.default_rng(seed)
    best, best_weights, wait, history = np.inf, None, 0, []
    for epoch in range(int(epochs)):
        order = rng.permutation(len(train))
        losses = [float(step(tf.constant(train[order[i:i + batch]]))) for i in range(0, len(order), batch)]
        val_loss = sum(float(evaluate(tf.constant(val[i:i + batch]))) * len(val[i:i + batch])
                       for i in range(0, len(val), batch)) / max(1, len(val))
        history.append((float(np.mean(losses)), val_loss))
        if verbose:
            print(f"epoch {epoch + 1}: loss {history[-1][0]:.4f}, val_loss {val_loss:.4f}", flush=True)
        if val_loss < best - 1e-6:
            best, wait = val_loss, 0
            best_weights = [v.numpy() for v in variables]
        else:
            wait += 1
            if wait >= patience:
                break
    if best_weights is not None:
        for v, w in zip(variables, best_weights):
            v.assign(w)
    return history


class TemporalVAE(ICSDetector):
    """CondAttr's temporal VAE as a detector of this repository (module docstring)."""

    def __init__(self, **kwargs):
        params = {
            'nI': None,
            'history': 49,          # the window is history + 1 = 50 rows, the scored row last
            'latent': 8,
            'hidden': [50, 100, 200],
            'rec_weight': 3.0,
            'stride': 50,           # a training window every 50 rows (theirs: disjoint windows)
            'lr': 1e-3,
            'patience': 20,
            'verbose': 0,
        }
        params.update(kwargs)
        self.params = params
        self.inner = None

    @property
    def window(self) -> int:
        return int(self.params['history']) + 1

    def create_model(self):
        self.encoder, self.decoder, self.inner = build_time_vae(self.window, self.params['nI'],
                                                                tuple(self.params['hidden']), self.params['latent'])
        if self.params['verbose']:
            self.inner.summary()
        return self.inner

    def windows(self, x: np.ndarray, rows) -> np.ndarray:
        """The windows ending at ``rows`` (n, history + 1, d)."""
        rows = np.asarray(rows, dtype=np.int64)
        offsets = np.arange(-int(self.params['history']), 1)
        return np.asarray(x[rows[:, None] + offsets[None, :]], dtype=np.float32)

    def _fit(self, train: np.ndarray, val: np.ndarray, epochs: int, batch_size: int, use_callbacks: bool, verbose=1):
        if self.inner is None:
            self.create_model()
        hist = fit_vae(self.encoder, self.decoder, train, val, epochs=epochs, batch=batch_size,
                       patience=int(self.params['patience']) if use_callbacks else 10 ** 9,
                       rec_weight=float(self.params['rec_weight']), lr=float(self.params['lr']),
                       seed=int(self.params.get('seed', np.random.randint(2 ** 31))), verbose=verbose)
        self.params['epochs_run'] = len(hist)

    def train_by_idx(self, Xfull, train_idxs, val_idxs, use_callbacks=False, **train_params):
        """main_train.py's forecaster path: windows ending at the training rows, one every
        ``stride`` rows; validation windows ending at the validation rows (same stride)."""
        stride = max(1, int(self.params['stride']))
        first = int(self.params['history'])
        train_rows = np.asarray(train_idxs)[np.asarray(train_idxs) >= first][::stride]
        val_rows = np.asarray(val_idxs)[np.asarray(val_idxs) >= first][::stride]
        self._fit(self.windows(Xfull, train_rows), self.windows(Xfull, val_rows),
                  int(train_params.get('epochs', 300)), int(train_params.get('batch_size', 512)), use_callbacks,
                  verbose=int(train_params.get('verbose', 1)))

    def train(self, x, use_callbacks=False, **train_params):
        rows = np.arange(int(self.params['history']), len(x))
        split = int(len(rows) * 0.8)
        stride = max(1, int(self.params['stride']))
        self._fit(self.windows(x, rows[:split:stride]), self.windows(x, rows[split::stride]),
                  int(train_params.get('epochs', 300)), int(train_params.get('batch_size', 512)), use_callbacks)

    def errors_by_idxs(self, x, idxs, bs: int = 2048) -> np.ndarray:
        """Per-feature errors (n, d) of the windows ending at ``idxs``: the squared
        reconstruction error averaged over the window rows."""
        idxs = np.asarray(idxs, dtype=np.int64)
        out = np.empty((len(idxs), x.shape[1]))
        for i in range(0, len(idxs), bs):
            w = self.windows(x, idxs[i:i + bs])
            out[i:i + len(w)] = np.mean(np.square(self.inner.predict(w, verbose=0, batch_size=bs) - w), axis=1)
        return out

    def reconstruction_errors(self, x, batches=False, eval_batch_size=2048, **keras_params):
        """Per-feature errors of the rows history .. n - 1 (as the forecasters' rows)."""
        return self.errors_by_idxs(x, np.arange(int(self.params['history']), len(x)), eval_batch_size)

    def detect(self, x, theta, window=1, batches=False, eval_batch_size=2048, **keras_params):
        return self.cached_detect(self.reconstruction_errors(x).mean(axis=1), theta, window)

    def save(self, filename):
        self.params['model_type'] = 'TVAE'
        super().save(filename)
