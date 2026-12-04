"""The detector of ShaTS (Franco de la Peña, Perales Gómez, Fernández Maimó, arXiv
2506.01450, 2025, sec. 5.3): a stacked bidirectional LSTM that classifies a window of
10 rows as normal or attack, written from the paper (its repository has the explainer
only).

  input    a window of history + 1 = 10 rows ending at the classified row (the window's
           label is that of its last row), standardised features
  network  stacked Bidirectional(LSTM) layers, dropout between them, a dense output
           with a sigmoid: the probability of an attack (threshold 0.5)
  training supervised, focal loss, Adam; windows every 3 rows (their stride)

Their grid search (Table 3, best values in bold): 32 hidden units, 2 layers, dropout
0.2, learning rate 0.001, 5 epochs, focal loss alpha = 1 and gamma = 2. Their eq. 6
weights the normal windows by (1 - alpha), which is 0 at alpha = 1; alpha = 1, gamma =
2 are the defaults of the common implementation alpha (1 - p_t)^gamma BCE, used here
(both classes weighted). Not given there: the batch (128 here).

Supervised: it needs labelled attacks. main_train_classifier.py trains it on TEP with
cross-fitting (each manipulation run is classified by a model that never saw an attack
on the same feature).
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from .detector import ICSDetector


def focal_loss(alpha: float = 1.0, gamma: float = 2.0):
    """alpha (1 - p_t)^gamma BCE(y, p), averaged."""
    def loss(y_true, y_pred):
        y = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
        p = tf.clip_by_value(tf.reshape(y_pred, [-1]), 1e-7, 1 - 1e-7)
        bce = -(y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p))
        p_t = y * p + (1 - y) * (1 - p)
        return tf.reduce_mean(alpha * tf.pow(1 - p_t, gamma) * bce)
    return loss


class StackedBiLSTM(ICSDetector):
    """ShaTS's classifier as a detector of this repository: its score is the
    probability of an attack."""

    def __init__(self, **kwargs):
        params = {
            'nI': None,
            'history': 9,        # the window: history + 1 = 10 rows, the classified row last
            'units': 32,
            'layers': 2,
            'dropout': 0.2,
            'lr': 1e-3,
            'epochs': 5,
            'batch_size': 128,
            'focal_alpha': 1.0,
            'focal_gamma': 2.0,
            'stride': 3,
            'verbose': 0,
        }
        params.update(kwargs)
        self.params = params
        self.inner = None

    @property
    def window(self) -> int:
        return int(self.params['history']) + 1

    def create_model(self):
        p = self.params
        L = tf.keras.layers
        inp = tf.keras.Input((self.window, int(p['nI'])))
        h = inp
        for i in range(int(p['layers'])):
            last = i == int(p['layers']) - 1
            h = L.Bidirectional(L.LSTM(int(p['units']), return_sequences=not last))(h)
            if not last and float(p['dropout']) > 0:
                h = L.Dropout(float(p['dropout']))(h)
        out = L.Dense(1, activation="sigmoid")(h)
        model = tf.keras.Model(inp, out, name="BILSTM")
        model.compile(optimizer=tf.keras.optimizers.Adam(float(p['lr'])),
                      loss=focal_loss(float(p['focal_alpha']), float(p['focal_gamma'])), jit_compile=False)
        self.inner = model
        return model

    def windows(self, x: np.ndarray, rows) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        offsets = np.arange(-int(self.params['history']), 1)
        return np.asarray(x[rows[:, None] + offsets[None, :]], dtype=np.float32)

    def train(self, windows: np.ndarray, labels: np.ndarray, validation=None, verbose: int = 2, seed: int = 0):
        """Fit on labelled windows (n, history + 1, d), labels (n,) in {0, 1}."""
        if self.inner is None:
            self.create_model()
        tf.keras.utils.set_random_seed(seed)
        hist = self.inner.fit(windows, np.asarray(labels, np.float32), validation_data=validation,
                              epochs=int(self.params['epochs']), batch_size=int(self.params['batch_size']),
                              shuffle=True, verbose=verbose)
        self.params['history_loss'] = [float(v) for v in hist.history['loss']]
        if 'val_loss' in hist.history:
            self.params['history_val_loss'] = [float(v) for v in hist.history['val_loss']]

    def probabilities(self, x: np.ndarray, rows=None, bs: int = 4096) -> np.ndarray:
        """P(attack) of the windows ending at ``rows`` (default every row from history on)."""
        rows = np.arange(int(self.params['history']), len(x)) if rows is None else np.asarray(rows)
        out = np.empty(len(rows))
        for i in range(0, len(rows), bs):
            out[i:i + bs] = self.inner.predict(self.windows(x, rows[i:i + bs]), verbose=0, batch_size=bs)[:, 0]
        return out

    def detect(self, x, theta=0.5, window=1, **keras_params):
        return self.cached_detect(self.probabilities(x), theta, window)

    def save(self, filename):
        self.params['model_type'] = 'BILSTM'
        super().save(filename)
