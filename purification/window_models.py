"""Window autoencoder (MagNet reformer) and window VAE (Defense-GAN generator).

Both are 1-D convolutional networks over time (features are channels), trained on
benign windows only by main_train_purifier.py, written with plain tf.Variable / tf.nn
ops like the denoiser (weights in an .npz, independent of the Keras version).

    encoder: conv k5 -> conv k4 /2 -> conv k4 /2 -> conv k3 to `latent_channels`
             (the VAE has a second head for the log-variance)
    decoder: conv k3 -> x2 -> conv k3 -> x2 -> conv k3 -> conv k5 to the features

A window of L rows has a latent of ceil(L / 4) x latent_channels values (the window is
left-padded to a multiple of 4 by repeating its oldest row, as in the denoiser).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf

from .denoiser import _Params, _conv, _silu


class WindowAE(tf.Module):
    def __init__(self, n_features: int, channels: int = 64, latent_channels: int = 8,
                 variational: bool = False, seed: int = 0):
        super().__init__(name="window_vae" if variational else "window_ae")
        self.config = dict(n_features=int(n_features), channels=int(channels),
                           latent_channels=int(latent_channels), variational=bool(variational), seed=int(seed))
        self.variational = bool(variational)
        self.latent_channels = int(latent_channels)
        C = int(channels)
        p = _Params(seed)
        self.e0 = p.conv("enc/0", 5, n_features, C)
        self.e1 = p.conv("enc/1", 4, C, C)
        self.e2 = p.conv("enc/2", 4, C, C)
        self.mu = p.conv("enc/mu", 3, C, latent_channels)
        self.logvar = p.conv("enc/logvar", 3, C, latent_channels) if variational else None
        self.d0 = p.conv("dec/0", 3, latent_channels, C)
        self.d1 = p.conv("dec/1", 3, C, C)
        self.d2 = p.conv("dec/2", 3, C, C)
        self.out = p.conv("dec/out", 5, C, n_features)
        self.params = p.vars

    @staticmethod
    def _pad(length):
        return (-length) % 4

    def latent_shape(self, length):
        length = tf.cast(length, tf.int32)
        return tf.stack([(length + self._pad(length)) // 4, tf.constant(self.latent_channels)])

    def encode(self, x: tf.Tensor):
        """(mu, logvar) of the latent; logvar is None for the plain autoencoder."""
        pad = self._pad(tf.shape(x)[1])
        x = tf.concat([tf.repeat(x[:, :1, :], pad, axis=1), x], axis=1)
        h = _silu(_conv(x, self.e0))
        h = _silu(_conv(h, self.e1, stride=2))
        h = _silu(_conv(h, self.e2, stride=2))
        mu = _conv(h, self.mu)
        return mu, (_conv(h, self.logvar) if self.variational else None)

    def generate(self, z: tf.Tensor, length) -> tf.Tensor:
        """Decode a latent (B, ceil(L/4), latent_channels) into a window of `length` rows."""
        h = _silu(_conv(z, self.d0))
        h = _silu(_conv(tf.repeat(h, 2, axis=1), self.d1))
        h = _silu(_conv(tf.repeat(h, 2, axis=1), self.d2))
        out = _conv(h, self.out)
        return out[:, tf.shape(out)[1] - tf.cast(length, tf.int32):, :]

    def reconstruct(self, x: tf.Tensor) -> tf.Tensor:
        mu, _ = self.encode(x)
        return self.generate(mu, tf.shape(x)[1])

    # ------------------------------------------------------------------ io
    @property
    def variables_list(self) -> List[tf.Variable]:
        return list(self.params.values())

    def get_weights(self) -> Dict[str, np.ndarray]:
        return {k: v.numpy() for k, v in self.params.items()}

    def set_weights(self, weights: Dict[str, np.ndarray]) -> None:
        if set(weights) != set(self.params):
            raise ValueError("weight names differ from the model's")
        for k, v in self.params.items():
            if tuple(v.shape) != tuple(weights[k].shape):
                raise ValueError(f"shape mismatch for {k}: {v.shape} vs {weights[k].shape}")
            v.assign(weights[k])


def save_window_model(directory: str, model: WindowAE, meta: dict) -> None:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "weights.npz", **{k.replace("/", "__"): v for k, v in model.get_weights().items()})
    with (path / "config.json").open("w") as fd:
        json.dump(dict(model=model.config, **meta), fd, indent=1)


def load_window_model(directory: str) -> Tuple[WindowAE, dict]:
    path = Path(directory)
    with (path / "config.json").open() as fd:
        config = json.load(fd)
    model = WindowAE(**config["model"])
    data = np.load(path / "weights.npz")
    model.set_weights({k.replace("__", "/"): data[k] for k in data.files})
    return model, config
