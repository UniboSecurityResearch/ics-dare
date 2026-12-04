"""FM-based attack attribution (Avdalović, Khoury, Taha, Bou-Harb, "Enhancing Network
Security Management in Water Systems using FM-based Attack Attribution", arXiv
2503.01229, 2025), written from the paper (no code is published).

The method (FM in main_attribution.py): Gaussian perturbations of the input window
(variance 0.05), the detector's anomaly score of each, a second-order factorization
machine y = b + w'x + sum_{i<j} <v_i, v_j> x_i x_j (10 latent factors) fitted to them
with a locality-weighted squared loss and an L1 penalty (lambda = 1, Adam), and the
attribution of each input w_combined = alpha w + beta (mean|w| / (mean|W| n)) sum_j W_:,j
(their eq. 9, W = V V', alpha = beta = 0.5: FM(0.5); FM(0.7) is alpha 0.3, beta 0.7).

Its detectors are those of Fung et al. ("following the configurations outlined in [8]":
CNN and LSTM forecasters, two layers of 64 units, a history of 50 rows, Adam, 80/20
split), i.e. models/tep_cnn_fung and models/tep_lstm_fung here: there is no separate FM
detector. Its timing: at the detection, the attributions of each of the following 50
rows averaged ("realistic timing"): main_attribution.py --timing practical
--lemna-rows 50 and the report's time-averaged rank (--rank tavg).

Not fixed by the paper, chosen here: the number of samples (500, LEMNA's), the sample
weights (LIME's exponential kernel of the distance, width 0.75 sqrt(inputs)), the inputs
of the FM (below), the loss (weighted sum of squares + L1), the epochs (300, full batch,
learning rate 0.01). The paper perturbs "the d x n window" and fits the FM on features
without saying how the window becomes its input: ``perturbation="feature"`` (default)
adds one offset per feature to all the rows of the window and the FM's inputs are these
d offsets, so its pairwise terms are between features (the sensor-actuator interactions
of the paper); ``"cell"`` perturbs each cell and uses the flattened window (L d inputs,
more than the samples: it ranks at random on TEP).
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def fm_attribution(score_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, rng: np.random.Generator,
                   samples: int = 500, variance: float = 0.05, factors: int = 10, lam: float = 1.0,
                   alpha: float = 0.5, beta: float = 0.5, epochs: int = 300, lr: float = 0.01,
                   seed: int = 0, perturbation: str = "feature") -> np.ndarray:
    """The attribution of the score of the window ``x`` (L, d): (d,) for
    ``perturbation="feature"``, (L, d) for ``"cell"`` (module docstring)."""
    import tensorflow as tf
    shape = x.shape
    if perturbation == "feature":
        noise = np.sqrt(variance) * rng.standard_normal((samples, shape[-1]))
        noise[0] = 0.0
        pert = (x[None] + noise[:, None, :]).astype(np.float32)
        X = noise.astype(np.float32)
    elif perturbation == "cell":
        noise = np.sqrt(variance) * rng.standard_normal((samples,) + shape)
        noise[0] = 0.0
        pert = (x[None] + noise).astype(np.float32)
        X = noise.reshape(samples, -1).astype(np.float32)
    else:
        raise ValueError(f"perturbation {perturbation!r}: feature or cell")
    out_shape = (shape[-1],) if perturbation == "feature" else shape
    p = X.shape[1]
    y = np.asarray(score_fn(pert), dtype=np.float32)
    dist2 = np.sum((X - X[0]) ** 2, axis=1)
    width = 0.75 * np.sqrt(p)
    weights = np.exp(-dist2 / width ** 2).astype(np.float32)

    tf.random.set_seed(seed)
    Xt, yt, wt = tf.constant(X), tf.constant(y), tf.constant(weights)
    b = tf.Variable(float(np.mean(y)))
    w = tf.Variable(tf.zeros(p))
    V = tf.Variable(tf.random.normal((p, factors), stddev=0.01))
    opt = tf.keras.optimizers.Adam(lr)

    @tf.function
    def step():
        with tf.GradientTape() as tape:
            xv = tf.matmul(Xt, V)
            inter = 0.5 * tf.reduce_sum(tf.square(xv) - tf.matmul(tf.square(Xt), tf.square(V)), axis=1)
            pred = b + tf.linalg.matvec(Xt, w) + inter
            loss = tf.reduce_sum(wt * tf.square(yt - pred)) + lam * (tf.reduce_sum(tf.abs(w))
                                                                      + tf.reduce_sum(tf.abs(V)))
        grads = tape.gradient(loss, [b, w, V])
        opt.apply_gradients(zip(grads, [b, w, V]))

    for _ in range(int(epochs)):
        step()
    w_np, V_np = w.numpy().astype(np.float64), V.numpy().astype(np.float64)
    inter = V_np @ V_np.sum(axis=0) - np.sum(V_np ** 2, axis=1)  # sum_j<>i of W_ij, W = V V'
    mean_w = np.mean(np.abs(w_np))
    mean_W = np.mean(np.abs(V_np @ V_np.T))
    scale = mean_w / (mean_W * p) if mean_W > 0 else 0.0
    return (alpha * w_np + beta * scale * inter).reshape(out_shape).astype(np.float32)


def explain(explainer, inp: np.ndarray, observed: np.ndarray, **kw) -> np.ndarray:
    """FM: |w_combined| of each instance's input window, (n, d)."""
    out = np.empty((len(inp), inp.shape[-1]), dtype=np.float32)
    d = inp.shape[-1]
    for i in range(len(inp)):
        obs = observed[i]
        out[i] = np.abs(fm_attribution(lambda xs: explainer.score(xs, np.broadcast_to(obs, (len(xs), d))),
                                       inp[i], explainer.rng, **kw))
    return out
