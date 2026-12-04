"""STA-GNN: the spatio-temporal attention graph neural network of Koistinen, Hellsten,
Herttuainen and Kaski ("Spatio-Temporal Attention Graph Neural Network: Explaining
Causalities with Attention", arXiv 2603.10676, 2026), written from the paper (no code is
published). Each feature is an entity (a node) with one value per row (F = 1, the
paper's physical-level setting).

  input       a window of W rows (n, W, N)
  projection  H_t = Linear(X_t) + P_t, P a learnt positional embedding     (eq. 1)
  temporal    per node, multi-head self-attention over the W rows with a causal mask,
              mean over the rows, LayerNorm: H (n, N, d)                     (eqs. 2-6)
  spatial     S = H H' / sqrt(d) + lambda E_n E_n' (E_n the l2-normalised learnt node
              embedding, lambda learnt), A = softmax(Q K' / (sqrt(d_h) T) + S) per head
              with only the top-k entries of each row kept (T learnt), H_sp = A V + beta H
                                                                             (eqs. 7-13)
  decoder     LayerNorm, then a two-layer MLP (ReLU) per node: one value per node (eq. 15)

Trained, like GDN which inspires it, to predict the row after the window from normal
data only (the paper: "the decoder producing predictions", with a causal mask in the
temporal attention); loss = MSE (the paper's MixedLoss with continuous features only:
the repository standardises every feature). Anomaly score: the mean over the nodes of
the per-node squared error (sec. 3.3), i.e. the score of the repository's forecasters;
the per-node errors are the paper's explanation (attribution/stagnn.py), the attention
matrix A and the similarity S_ctx its two graphs (sec. 3.4).

Hyperparameters of the paper (Table 3, sec. 4.1): d = 128, 4 attention heads, top-k 6,
weight decay 1e-4 (AdamW), lambda initialised at 10, T at 0.9, window 6 ("no
improvement ... for window sizes greater than 6"). Not given there, chosen here: 4
heads in the temporal attention as well, beta initialised at 1, the scaling of
H H' by 1/sqrt(d) (unscaled, its entries are of order d and swamp the attention logits),
learning rate 1e-3, the MLP width d, the batch and the epochs of main_train.py (early
stopping on the chronological validation part). Not implemented: the static prior graph
A_static (none for TEP) and the conformal threshold (sec. 3.6); the benchmark uses the
same thresholds for every detector.

All the parameters live in one Keras layer (``STAGNNCore``, registered for loading), so
the .h5 of main_train.py reloads with tf.keras.models.load_model after importing this
module (purification.common.load_detector does).
"""
from __future__ import annotations

import math

import numpy as np
import tensorflow as tf

from .gru import GatedRecurrentUnit


@tf.keras.utils.register_keras_serializable(package="stagnn")
class STAGNNCore(tf.keras.layers.Layer):
    """The whole STA-GNN: (n, W, N) -> (n, N), or with ``graphs=True`` -> (prediction,
    attention A averaged over the heads (n, N, N), contextual similarity S_ctx (n, N, N))."""

    def __init__(self, window: int, nodes: int, dim: int = 128, heads: int = 4, temporal_heads: int = 4,
                 topk: int = 6, prior_scale: float = 10.0, temperature: float = 0.9, beta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        if dim % heads or dim % temporal_heads:
            raise ValueError("dim must be divisible by the numbers of heads")
        self.window, self.nodes, self.dim = int(window), int(nodes), int(dim)
        self.heads, self.temporal_heads = int(heads), int(temporal_heads)
        self.topk = int(min(topk, nodes))
        self.prior_scale, self.temperature, self.beta0 = float(prior_scale), float(temperature), float(beta)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(window=self.window, nodes=self.nodes, dim=self.dim, heads=self.heads,
                   temporal_heads=self.temporal_heads, topk=self.topk, prior_scale=self.prior_scale,
                   temperature=self.temperature, beta=self.beta0)
        return cfg

    def _w(self, name, shape, init="glorot_uniform"):
        return self.add_weight(name=name, shape=shape, initializer=init, trainable=True)

    def build(self, input_shape):
        d, W, N = self.dim, self.window, self.nodes
        normal = tf.keras.initializers.RandomNormal(stddev=0.02)
        self.w_in, self.b_in = self._w("w_in", (1, d)), self._w("b_in", (d,), "zeros")
        self.pos = self._w("pos", (W, d), normal)
        self.t_q, self.t_k, self.t_v, self.t_o = (self._w(f"t_{n}", (d, d)) for n in "qkvo")
        self.t_bo = self._w("t_bo", (d,), "zeros")
        self.ln1_g, self.ln1_b = self._w("ln1_g", (d,), "ones"), self._w("ln1_b", (d,), "zeros")
        self.emb = self._w("node_embedding", (N, d), tf.keras.initializers.RandomNormal(stddev=1.0))
        self.lam = self._w("prior_scale", (), tf.keras.initializers.Constant(self.prior_scale))
        self.log_t = self._w("log_temperature", (), tf.keras.initializers.Constant(math.log(self.temperature)))
        self.beta = self._w("beta", (), tf.keras.initializers.Constant(self.beta0))
        self.s_q, self.s_k, self.s_v = (self._w(f"s_{n}", (d, d)) for n in "qkv")
        self.ln2_g, self.ln2_b = self._w("ln2_g", (d,), "ones"), self._w("ln2_b", (d,), "zeros")
        self.m_w1, self.m_b1 = self._w("mlp_w1", (d, d)), self._w("mlp_b1", (d,), "zeros")
        self.m_w2, self.m_b2 = self._w("mlp_w2", (d, 1)), self._w("mlp_b2", (1,), "zeros")
        super().build(input_shape)

    @staticmethod
    def _layer_norm(x, g, b, eps=1e-5):
        mean, var = tf.nn.moments(x, axes=[-1], keepdims=True)
        return (x - mean) * tf.math.rsqrt(var + eps) * g + b

    @staticmethod
    def _split(x, heads):  # (..., L, d) -> (..., heads, L, d / heads)
        shape = tf.shape(x)
        x = tf.reshape(x, tf.concat([shape[:-1], [heads, -1]], axis=0))
        rank = len(x.shape)
        perm = list(range(rank - 3)) + [rank - 2, rank - 3, rank - 1]
        return tf.transpose(x, perm)

    @staticmethod
    def _merge(x):  # (..., heads, L, dh) -> (..., L, heads * dh)
        rank = len(x.shape)
        perm = list(range(rank - 3)) + [rank - 2, rank - 3, rank - 1]
        x = tf.transpose(x, perm)
        shape = tf.shape(x)
        return tf.reshape(x, tf.concat([shape[:-2], [-1]], axis=0))

    def embed(self, x):
        """Temporal block: (n, W, N) -> H (n, N, d)."""
        x = tf.transpose(tf.cast(x, self.compute_dtype), [0, 2, 1])[..., None]      # (n, N, W, 1)
        h = tf.matmul(x, self.w_in) + self.b_in + self.pos                           # (n, N, W, d)
        q, k, v = (self._split(tf.matmul(h, w), self.temporal_heads) for w in (self.t_q, self.t_k, self.t_v))
        dh = self.dim // self.temporal_heads
        logits = tf.matmul(q, k, transpose_b=True) / math.sqrt(dh)                  # (n, N, h, W, W)
        causal = tf.linalg.band_part(tf.ones((self.window, self.window)), -1, 0)
        logits += (1.0 - causal) * -1e9
        att = self._merge(tf.matmul(tf.nn.softmax(logits, axis=-1), v))               # (n, N, W, d)
        att = tf.matmul(att, self.t_o) + self.t_bo
        return self._layer_norm(tf.reduce_mean(att, axis=2), self.ln1_g, self.ln1_b)

    def spatial(self, h):
        """Spatial block: H (n, N, d) -> (H_sp (n, N, d), A (n, heads, N, N), S_ctx (n, N, N))."""
        s_ctx = tf.matmul(h, h, transpose_b=True) / math.sqrt(self.dim)
        e = tf.math.l2_normalize(self.emb, axis=-1)
        s = s_ctx + self.lam * tf.matmul(e, e, transpose_b=True)
        q, k, v = (self._split(tf.matmul(h, w), self.heads) for w in (self.s_q, self.s_k, self.s_v))
        dh = self.dim // self.heads
        logits = tf.matmul(q, k, transpose_b=True) / (math.sqrt(dh) * tf.exp(self.log_t)) + s[:, None]
        kth = tf.math.top_k(logits, k=self.topk).values[..., -1:]
        logits = tf.where(logits >= kth, logits, tf.fill(tf.shape(logits), tf.constant(-1e9, logits.dtype)))
        a = tf.nn.softmax(logits, axis=-1)
        return self._merge(tf.matmul(a, v)) + self.beta * h, a, s_ctx

    def call(self, x, graphs: bool = False):
        h_sp, a, s_ctx = self.spatial(self.embed(x))
        z = self._layer_norm(h_sp, self.ln2_g, self.ln2_b)
        y = tf.matmul(tf.nn.relu(tf.matmul(z, self.m_w1) + self.m_b1), self.m_w2) + self.m_b2
        y = y[..., 0]
        if graphs:
            return y, tf.reduce_mean(a, axis=1), s_ctx
        return y


def build_stagnn(window: int, nodes: int, dim: int = 128, heads: int = 4, topk: int = 6, **kw) -> tf.keras.Model:
    inp = tf.keras.Input((window, nodes))
    return tf.keras.Model(inp, STAGNNCore(window, nodes, dim, heads, topk=topk, name="stagnn", **kw)(inp),
                          name="STAGNN")


def graphs(model: tf.keras.Model, windows: np.ndarray, batch: int = 1024):
    """(prediction (n, N), attention A averaged over the heads (n, N, N), contextual
    similarity S_ctx (n, N, N)) of the windows (n, W, N) (attribution/stagnn.py)."""
    core = model.get_layer("stagnn")
    outs = [core(tf.constant(np.asarray(windows[i:i + batch], np.float32)), graphs=True)
            for i in range(0, len(windows), batch)]
    return tuple(np.concatenate([o[j].numpy() for o in outs]) for j in range(3))


class STAGNN(GatedRecurrentUnit):
    """STA-GNN as a forecaster of main_train.py: the windowed training, detection and
    errors are those of the repository's recurrent forecasters (detector/gru.py); only the
    network differs."""

    def __init__(self, **kwargs):
        params = {
            'nI': None,
            'history': 6,
            'dim': 128,
            'heads': 4,
            'topk': 6,
            'lr': 1e-3,
            'weight_decay': 1e-4,
            'loss': 'mse',
            'verbose': 0,
        }
        params.update(kwargs)
        self.params = params
        self.inner = None

    def create_model(self):
        p = self.params
        model = build_stagnn(int(p['history']), int(p['nI']), int(p['dim']), int(p['heads']), int(p['topk']))
        opt = tf.keras.optimizers.AdamW(learning_rate=float(p['lr']), weight_decay=float(p['weight_decay']))
        model.compile(loss=p.get('loss', 'mse'), optimizer=opt, jit_compile=False)
        if p['verbose']:
            model.summary()
        self.inner = model
        return model

    def save(self, filename):
        self.params['model_type'] = 'STAGNN'
        super().save(filename)


if __name__ == "__main__":
    print("Not a main file.")
