# Adapted from ics-anomaly-attribution (https://github.com/pwwl/ics-anomaly-attribution,
# commit 91e6947), Copyright 2023 Lujo Bauer, Clement Fung, Apache License 2.0:
# live_grad_explainer/*.py and live_bbox_explainer/score_generator.py, rewritten for
# TensorFlow 2 and for every detector of this repository. Differences: attribution/README.md.
"""Attribution of a detector's anomaly score to its input features.

For a scored row t the detector reads an input window and compares its prediction with
the observed row x[t]:

  AE           input x[t]                 (one row)
  LIN          input x[t-1]               (one row)
  CNN/DNN/GRU/LSTM  input x[t-h .. t-1]   (h rows)

and its anomaly score is the mean squared error over the d features. As in Fung et al.
(NDSS 2024) the observed row is held fixed and the attribution is over the input window,
an array (L, d) with L = 1 or h; ``aggregate`` sums its absolute values over time to get
one value per feature. The methods:

  MSE    the squared error of each feature at t (no gradient; the baseline of Fung et al.)
  SM     saliency map x gradient of the score w.r.t. the input, times the input
  SG     SmoothGrad: the gradient averaged over noisy copies of the input
         (sigma = sqrt(0.1 (max - min)) of the window, 50 copies), times the input
  IG     integrated gradients from a baseline (the mean benign window), 200 steps
  EG     expected gradients (Erion et al.): baselines drawn from benign windows, 200 samples
  LEMNA  the input perturbed 100 times (Gaussian, sigma 0.05), the squared errors
         regressed on it with an L1 penalty, the coefficients of the feature with the
         largest error; computed as in Fung et al.'s code, which in practice returns the
         input values (see fung_gflasso and attribution/README.md)
  SHAP   DeepSHAP (shap.DeepExplainer, optional dependency) of the prediction of the
         feature with the largest error
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import tensorflow as tf

from adversarial.constants import ONE_STEP_MODELS, POINT_MODELS
from adversarial.errors import history_index_matrix_np

METHODS = ("MSE", "SM", "SG", "IG", "EG", "LEMNA", "SHAP")
GRADIENT_METHODS = ("SM", "SG", "IG", "EG")


def aggregate(attribution: np.ndarray) -> np.ndarray:
    """(n, L, d) attributions to (n, d) per-feature scores: sum of absolute values over the
    input window (Fung et al., main_feature_properties.py). (n, d) is returned as it is."""
    a = np.asarray(attribution)
    return np.sum(np.abs(a), axis=1) if a.ndim == 3 else a


class DetectorExplainer:
    """The attribution methods for one detector of this repository.

    ``model`` is the Keras model of the detector (purification.common.load_detector);
    ``baseline`` (L, d) the IG baseline (the mean benign window) and ``background``
    (B, L, d) the benign windows EG and SHAP draw from (``benign_windows``,
    ``background_subset``)."""

    def __init__(self, model: tf.keras.Model, model_type: str, history: Optional[int],
                 baseline: Optional[np.ndarray] = None, background: Optional[np.ndarray] = None,
                 batch: int = 1024, seed: int = 0):
        self.model = model
        self.model_type = model_type
        self.one_row = model_type in POINT_MODELS or model_type in ONE_STEP_MODELS
        self.length = 1 if self.one_row else int(history)
        self.batch = int(batch)
        self.rng = np.random.default_rng(seed)
        self.baseline = None if baseline is None else np.asarray(baseline, dtype=np.float32)
        self.background = None if background is None else np.asarray(background, dtype=np.float32)
        self._grad_fn = tf.function(self._gradients, reduce_retracing=True)

    # ------------------------------------------------------------------ geometry
    @property
    def first_row(self) -> int:
        """First row of a test file the detector can score."""
        if self.model_type in POINT_MODELS:
            return 0
        return self.length

    def inputs(self, x: np.ndarray, rows: Sequence[int]) -> np.ndarray:
        """Input windows (n, L, d) of the scored ``rows`` of the series ``x``."""
        rows = np.asarray(rows, dtype=np.int64)
        if np.any(rows < self.first_row) or np.any(rows >= len(x)):
            raise ValueError(f"rows outside [{self.first_row}, {len(x)})")
        if self.model_type in POINT_MODELS:
            return np.asarray(x[rows][:, None, :], dtype=np.float32)
        return np.asarray(x[history_index_matrix_np(rows, self.length, 0)], dtype=np.float32)

    # ------------------------------------------------------------------ model
    def _call(self, inp: tf.Tensor) -> tf.Tensor:
        out = self.model(inp[:, 0, :] if self.one_row else inp, training=False)
        if isinstance(out, (list, tuple)):
            out = out[0]
        out = tf.cast(out, tf.float32)
        return tf.reshape(out, [tf.shape(inp)[0], -1])

    def predict(self, inp: np.ndarray) -> np.ndarray:
        outs = [self._call(tf.constant(inp[i:i + self.batch])).numpy() for i in range(0, len(inp), self.batch)]
        return np.concatenate(outs, axis=0)

    def errors(self, inp: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """Squared error of every feature (n, d); its mean is the anomaly score."""
        return np.square(self.predict(inp) - np.asarray(observed, dtype=np.float32))

    def score(self, inp: np.ndarray, observed: np.ndarray) -> np.ndarray:
        return self.errors(inp, observed).mean(axis=1)

    def _gradients(self, inp: tf.Tensor, observed: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            tape.watch(inp)
            # instances are independent: the gradient of the sum is each one's gradient
            loss = tf.reduce_sum(tf.reduce_mean(tf.square(self._call(inp) - observed), axis=1))
        return tape.gradient(loss, inp)

    def gradients(self, inp: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """Gradient of each instance's score w.r.t. its input window, (n, L, d)."""
        inp = np.asarray(inp, dtype=np.float32)
        observed = np.broadcast_to(np.asarray(observed, dtype=np.float32), (len(inp), inp.shape[-1]))
        outs = [self._grad_fn(tf.constant(inp[i:i + self.batch]), tf.constant(observed[i:i + self.batch])).numpy()
                for i in range(0, len(inp), self.batch)]
        return np.concatenate(outs, axis=0)

    # ------------------------------------------------------------------ methods
    def explain(self, method: str, inp: np.ndarray, observed: np.ndarray, **kw) -> np.ndarray:
        """Attributions of ``n`` instances: (n, d) for MSE, (n, L, d) otherwise."""
        fn = {"MSE": self.mse, "SM": self.saliency, "SG": self.smoothgrad, "IG": self.integrated_gradients,
              "EG": self.expected_gradients, "LEMNA": self.lemna, "SHAP": self.shap}.get(method)
        if fn is None:
            raise ValueError(f"unknown method {method!r} ({', '.join(METHODS)})")
        return fn(np.asarray(inp, dtype=np.float32), np.asarray(observed, dtype=np.float32), **kw)

    def mse(self, inp, observed):
        return self.errors(inp, observed)

    def saliency(self, inp, observed):
        return self.gradients(inp, observed) * inp

    def smoothgrad(self, inp, observed, samples: int = 50, noise: float = 0.1):
        out = np.empty_like(inp)
        for i in range(len(inp)):
            sigma = np.sqrt(noise * (inp[i].max() - inp[i].min()))
            noisy = inp[i][None] + sigma * self.rng.standard_normal((samples,) + inp[i].shape).astype(np.float32)
            out[i] = self.gradients(noisy, observed[i]).mean(axis=0) * inp[i]
        return out

    def _need_background(self, method):
        if self.background is None or len(self.background) == 0:
            raise ValueError(f"{method} needs benign background windows (benign_windows)")
        return self.background

    def integrated_gradients(self, inp, observed, steps: int = 200, baseline: Optional[np.ndarray] = None):
        base = self.baseline if baseline is None else np.asarray(baseline, np.float32)
        if base is None:
            raise ValueError("IG needs a baseline (the mean of benign_windows)")
        alphas = (np.arange(steps, dtype=np.float32) / steps)[:, None, None]  # left Riemann sum, as Fung et al.
        out = np.empty_like(inp)
        for i in range(len(inp)):
            path = base[None] + alphas * (inp[i] - base)[None]
            out[i] = self.gradients(path, observed[i]).mean(axis=0) * (inp[i] - base)
        return out

    def expected_gradients(self, inp, observed, samples: int = 200):
        bg = self._need_background("EG")
        out = np.empty_like(inp)
        for i in range(len(inp)):
            base = bg[self.rng.integers(len(bg), size=samples)]
            alpha = self.rng.uniform(size=(samples, 1, 1)).astype(np.float32)
            g = self.gradients(base + alpha * (inp[i][None] - base), observed[i])
            out[i] = np.mean(g * (inp[i][None] - base), axis=0)
        return out

    def lemna(self, inp, observed, samples: int = 100, noise: float = 0.05, solver: str = "fung"):
        """Perturb the input, regress the squared errors of every feature on the perturbed
        inputs with an L1 penalty, keep the coefficients of the top-error feature.

        solver "fung" (default) repeats the computation of Fung et al.'s code
        (``fung_gflasso``); "exact" solves the same L1 problem to convergence
        (``l1_linear_fit``). The two differ completely: attribution/README.md, LEMNA."""
        if solver not in ("fung", "exact"):
            raise ValueError(f"LEMNA solver {solver!r}: fung or exact")
        out = np.empty_like(inp)
        for i in range(len(inp)):
            top = int(np.argmax(self.errors(inp[i][None], observed[i][None])[0]))
            pert = inp[i][None] + noise * self.rng.standard_normal((samples,) + inp[i].shape).astype(np.float32)
            errors = self.errors(pert, np.broadcast_to(observed[i], (samples, inp.shape[-1])))
            x = pert.reshape(samples, -1)
            if solver == "fung":
                coef = fung_gflasso(x, errors)[:-1, top]
            else:
                coef = l1_linear_fit(x, errors[:, top], 2.0)[:-1]
            out[i] = coef.reshape(inp[i].shape)
        return out

    def shap(self, inp, observed):
        try:
            import shap
        except ImportError as e:  # not in the container: pip install shap
            raise ImportError("SHAP needs the shap package (pip install shap)") from e
        bg = self._need_background("SHAP")
        flat = (lambda a: a[:, 0, :]) if self.one_row else (lambda a: a)
        explainer = shap.DeepExplainer(self.model, flat(bg))
        out = np.empty_like(inp)
        for i in range(len(inp)):
            top = int(np.argmax(self.errors(inp[i][None], observed[i][None])[0]))
            values = explainer.shap_values(flat(inp[i][None]))
            v = values[top] if isinstance(values, list) else np.asarray(values)[..., top]
            out[i] = np.asarray(v).reshape(inp[i].shape)
        return out


def fung_gflasso(x: np.ndarray, y: np.ndarray, lam: float = 1.0, gamma: float = 1.0, eps: float = 1.0,
                 max_iter: int = 100, tol: float = 1e-5) -> np.ndarray:
    """The coefficients LEMNA gets in Fung et al.'s code: (columns of x, then a bias) x tasks.

    Their LEMNA fits ``pygflasso.MultiTaskGFLasso(np.identity(d), max_iter=100,
    tol=1e-5)`` (lambda = gamma = 1, eps = 1) to all d tasks (the squared errors of the d
    features) and keeps the task of the top-error feature. That is the smoothing proximal
    gradient method of Chen et al. (Ann. Appl. Stat. 2012) for the graph-guided fused
    lasso; with the identity graph its iteration is, written out here (pygflasso has no
    licence and is not copied):

        A  = clip([lam W, gamma W] / mu, -1, 1)                 (smoothed penalty)
        g  = X'(X W - Y) + lam A_1 + gamma A_2
        B  = soft_threshold(W - g / L, lam / L)
        Z <- Z - (t + 1) g / (2 L);   W = (t + 1)/(t + 3) B + 2/(t + 3) Z

    with X the inputs and a column of ones, mu = eps / (2 D), D = p k (p columns, k
    tasks), L = largest eigenvalue of X'X + (lam^2 + 2 gamma^2) / mu, stopping after
    max_iter steps or when the mean change of B is at most tol. L is in the millions for
    any realistic window, so the 100 steps stay near the first gradient: the result is
    proportional to X'Y, i.e. to the input values (attribution/README.md). Checked
    against pygflasso to rounding (largest eigenvalue from X X', the same number)."""
    xb = np.hstack([np.asarray(x, dtype=np.float64), np.ones((len(x), 1))])
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    p, k = xb.shape[1], y.shape[1]
    mu = eps / (2.0 * p * k)  # D = 0.5 p (k tasks + k self-edges)
    lip = float(np.linalg.eigvalsh(xb @ xb.T).max()) + (lam ** 2 + 2 * gamma ** 2) / mu
    w = np.zeros((p, k))
    z = np.zeros((p, k))
    b_prev = None
    b = w
    for t in range(max_iter):
        a1 = np.clip(lam * w / mu, -1.0, 1.0)
        a2 = np.clip(gamma * w / mu, -1.0, 1.0)
        grad = xb.T @ (xb @ w - y) + lam * a1 + gamma * a2
        v = w - grad / lip
        b = np.sign(v) * np.maximum(np.abs(v) - lam / lip, 0.0)
        z = z - 0.5 * (t + 1) * grad / lip
        w = ((t + 1) / (t + 3)) * b + (2 / (t + 3)) * z
        if b_prev is not None and np.mean(np.abs(b - b_prev)) <= tol:
            break
        b_prev = b
    return b


def l1_linear_fit(x: np.ndarray, y: np.ndarray, l1: float) -> np.ndarray:
    """Coefficients (input columns, then a bias) minimising
    0.5 ||[x 1] w - y||^2 + l1 ||w||_1 (the bias is penalised too), to convergence.

    The problem fung_gflasso stands for: with the identity task graph the fusion term
    of the graph-guided fused lasso is gamma ||W||_1, so the penalty is
    (lambda + gamma) ||W||_1 = 2 ||W||_1 and the tasks are independent. Solved by
    coordinate descent (scikit-learn). With the inputs not centred and this penalty it
    keeps a handful of coefficients (LEMNA --lemna-solver exact)."""
    from sklearn.linear_model import Lasso

    x = np.asarray(x, dtype=np.float64)
    design = np.hstack([x, np.ones((len(x), 1))])
    # scikit-learn's objective is (1 / 2n) ||y - Xw||^2 + alpha ||w||_1
    fit = Lasso(alpha=l1 / len(x), fit_intercept=False, max_iter=20000, tol=1e-4)
    fit.fit(design, np.asarray(y, dtype=np.float64))
    return fit.coef_


def benign_windows(explainer: DetectorExplainer, x_train: np.ndarray, count: int = 5000,
                   validation: float = 0.2) -> np.ndarray:
    """``count`` benign input windows, evenly spaced over the last ``validation`` share of
    the training file (the chronological validation part of main_train.py): the IG
    baseline is their mean (Fung et al.: 5000 validation windows); EG and SHAP draw from
    ``background_subset``."""
    n = len(x_train)
    start = max(int(n * (1 - validation)), explainer.first_row)
    rows = np.unique(np.linspace(start, n - 1, num=min(count, n - start)).astype(np.int64))
    return explainer.inputs(x_train, rows)


def background_subset(windows: np.ndarray, count: int = 500) -> np.ndarray:
    """``count`` evenly spaced windows (Fung et al.: 500 of the 5000)."""
    idx = np.unique(np.linspace(0, len(windows) - 1, num=min(count, len(windows))).astype(np.int64))
    return windows[idx]


def explain_rows(explainer: DetectorExplainer, x: np.ndarray, rows: Sequence[int],
                 methods: Sequence[str], options: Optional[Dict[str, dict]] = None) -> Dict[str, np.ndarray]:
    """Attributions of the scored ``rows`` of ``x`` for every method: method -> (n, d)
    MSE or (n, L, d)."""
    rows = np.asarray(rows, dtype=np.int64)
    inp = explainer.inputs(x, rows)
    observed = np.asarray(x[rows], dtype=np.float32)
    return {m: explainer.explain(m, inp, observed, **((options or {}).get(m, {}))) for m in methods}
