# Adapted from ics-anomaly-attribution (https://github.com/pwwl/ics-anomaly-attribution,
# commit 91e6947), Copyright 2023 Lujo Bauer, Clement Fung, Apache License 2.0:
# live_grad_explainer/*.py and live_bbox_explainer/score_generator.py, rewritten for
# TensorFlow 2 and for every detector of this repository. Differences: attribution/README.md.
"""Attribution of a detector's anomaly score to its input features.

For a scored row t the detector reads an input window and compares its prediction with
the observed row x[t]:

  AE           input x[t]                 (one row)
  LIN          input x[t-1]               (one row)
  CNN/DNN/GRU/LSTM/STAGNN  input x[t-h .. t-1]   (h rows)

and its anomaly score is the mean squared error over the d features. Two detectors read
a window that ends at the scored row, x[t-h .. t] (h + 1 rows), and have no separate
observed row: TVAE (CondAttr's VAE, detector/timevae.py) reconstructs the window, its
per-feature error is the squared error averaged over the window rows and its score their
mean; BILSTM (ShaTS's classifier, detector/bilstm.py) outputs the probability of an
attack, its score, and has no per-feature error (MSE, LEMNA-FUNG and SHAP do not apply).
For both, the attributions explain the detector's function of the window as it is. As in Fung et al.
(NDSS 2024) the observed row is held fixed and the attribution is over the input window,
an array (L, d) with L = 1 or h; ``aggregate`` sums its absolute values over time to get
one value per feature. The methods:

  MSE    the squared error of each feature at t (no gradient; the baseline of Fung et al.)
  SM     saliency map x gradient of the score w.r.t. the input, times the input
  SG     SmoothGrad: the gradient averaged over noisy copies of the input
         (sigma = sqrt(0.1 (max - min)) of the window, 50 copies), times the input
  IG     integrated gradients from a baseline (the mean benign window), 200 steps
  EG     expected gradients (Erion et al.): baselines drawn from benign windows, 200 samples
  LEMNA  LEMNA of Guo et al. (CCS 2018): 500 copies of the input with random cells
         nullified, a mixture of 6 linear regressions with a fused lasso over time fitted
         by EM, the coefficients of the component of the input (attribution/lemna.py)
  LEMNA-FUNG  legacy: the computation called LEMNA in Fung et al.'s code, kept to
         reproduce their numbers; it returns the input values, not an explanation
         (fung_gflasso, attribution/README.md)
  SHAP   DeepSHAP (shap.DeepExplainer, optional dependency) of the prediction of the
         feature with the largest error

The methods of the papers after Fung et al., one module each: SHATS (attribution/shats.py,
Franco de la Peña et al. 2025), CONDATTR (attribution/condattr.py, Mishra et al., ECML
PKDD 2026), FM (attribution/fm.py, Avdalović et al. 2025) and STAGNN (attribution/stagnn.py,
Koistinen et al. 2026: the per-node error, the explanation of the STA-GNN detector only).
They return one value per feature, (n, d).

LOOKBACK and LOOKBACK-ZR (attribution/lookback.py) do not explain the input window: they
look back from the explained row over the whole series and rank the features by when
their anomaly began (explain_rows and main_attribution.py pass them the series).

Reference methods that do not explain the detector, to tell what an explanation adds
(attribution/EVALUATION.md):

  VALUE   the input window itself: summed by ``aggregate``, how far each feature is from
          its training mean (in standard deviations, the data being standardised) over
          the window. What LEMNA-FUNG is proportional to.
  ZSCORE  |x[t] - mean| / std of the observed row: the error of a detector that always
          predicts the training mean (no model)
  RANDOM  uniform random scores (expected AvgRank 0.5)
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import tensorflow as tf

from adversarial.constants import CLASSIFIER_MODELS, ONE_STEP_MODELS, POINT_MODELS, WINDOW_MODELS
from adversarial.errors import history_index_matrix_np

METHODS = ("MSE", "SM", "SG", "IG", "EG", "LEMNA", "LEMNA-FUNG", "SHAP", "SHATS", "CONDATTR", "FM", "STAGNN",
           "LOOKBACK", "LOOKBACK-ZR", "VALUE", "ZSCORE", "RANDOM")
# methods that need the whole series up to the explained row, not only its input window
# (attribution/lookback.py; main_attribution.py calls them with the series)
SERIES_METHODS = ("LOOKBACK", "LOOKBACK-ZR")
# methods that need the per-feature errors of the detector (not a classifier's)
ERROR_METHODS = ("MSE", "LEMNA-FUNG", "SHAP")
GRADIENT_METHODS = ("SM", "SG", "IG", "EG")
REFERENCE_METHODS = ("VALUE", "ZSCORE", "RANDOM")


def aggregate(attribution: np.ndarray) -> np.ndarray:
    """(n, L, d) attributions to (n, d) per-feature scores: sum of absolute values over the
    input window (Fung et al., main_feature_properties.py). (n, d) is returned as it is."""
    a = np.asarray(attribution)
    return np.sum(np.abs(a), axis=1) if a.ndim == 3 else a


class DetectorExplainer:
    """The attribution methods for one detector of this repository.

    ``model`` is the Keras model of the detector (purification.common.load_detector), or
    an IPAL baseline (baselines/): its window is the ``history`` rows before the scored
    row AND the row itself (a baseline judges the row instead of predicting it), its
    per-feature scores replace the squared errors and its score is their maximum; only
    the methods without gradients (MSE, LEMNA, LEMNA-FUNG) apply to it.
    ``baseline`` (L, d) is the IG baseline (the mean benign window) and ``background``
    (B, L, d) the benign windows EG and SHAP draw from (``benign_windows``,
    ``background_subset``). ``mean`` and ``std`` (d,) are the benign statistics of the
    reference methods VALUE and ZSCORE (default 0 and 1: standardised data)."""

    def __init__(self, model: tf.keras.Model, model_type: str, history: Optional[int],
                 baseline: Optional[np.ndarray] = None, background: Optional[np.ndarray] = None,
                 batch: int = 1024, seed: int = 0):
        self.model = model
        self.model_type = model_type
        self.is_baseline = hasattr(model, "feature_scores")
        self.window_model = model_type in WINDOW_MODELS
        self.classifier = model_type in CLASSIFIER_MODELS
        # the input window ends at the scored row (no separate observed row)
        self.ends_at_row = self.is_baseline or self.window_model or self.classifier
        self.one_row = not self.is_baseline and (model_type in POINT_MODELS or model_type in ONE_STEP_MODELS)
        if self.is_baseline:
            self.length = int(model.history) + 1
        elif self.ends_at_row:
            self.length = int(history) + 1
        else:
            self.length = 1 if self.one_row else int(history)
        self.batch = int(batch)
        self.rng = np.random.default_rng(seed)
        self.baseline = None if baseline is None else np.asarray(baseline, dtype=np.float32)
        self.background = None if background is None else np.asarray(background, dtype=np.float32)
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        # SHATS and CONDATTR (attribution/shats.py, condattr.py, their setup): the
        # detector's threshold, ShaTS's background windows, CondAttr's retriever
        self.theta: Optional[float] = None
        self.shats_background: Optional[np.ndarray] = None
        self.shats_subsets: Optional[int] = None
        self.retriever = None
        self.condattr_k = 3
        self.shapley_output = "probability"  # or "score": the raw anomaly score
        self._grad_fn = tf.function(self._gradients, reduce_retracing=True)

    # ------------------------------------------------------------------ geometry
    @property
    def first_row(self) -> int:
        """First row of a test file the detector can score."""
        if self.ends_at_row:
            return self.length - 1
        if self.model_type in POINT_MODELS:
            return 0
        return self.length

    def window_rows(self, row: int) -> np.ndarray:
        """Rows of the series in the input window of the scored ``row`` (L,)."""
        r = int(row)
        if self.ends_at_row:
            return np.arange(r - self.length + 1, r + 1)
        if self.model_type in POINT_MODELS:
            return np.array([r])
        return np.arange(r - self.length, r)

    def inputs(self, x: np.ndarray, rows: Sequence[int]) -> np.ndarray:
        """Input windows (n, L, d) of the scored ``rows`` of the series ``x``."""
        rows = np.asarray(rows, dtype=np.int64)
        if np.any(rows < self.first_row) or np.any(rows >= len(x)):
            raise ValueError(f"rows outside [{self.first_row}, {len(x)})")
        if self.ends_at_row:  # x[r - history .. r], the row included
            return np.asarray(x[history_index_matrix_np(rows + 1, self.length, 0)], dtype=np.float32)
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
        """Squared error of every feature (n, d); its mean is the anomaly score. For a
        baseline: its per-feature scores of the last row of each window (the observed
        row is the last row of the window)."""
        if self.is_baseline:
            last = np.array([self.length - 1])
            return np.stack([self.model.feature_scores(np.asarray(w, dtype=np.float64), last)[0] for w in inp])
        if self.classifier:
            raise ValueError(f"{self.model_type} is a classifier: no per-feature errors (MSE, LEMNA-FUNG and SHAP "
                             "do not apply)")
        if self.window_model:  # the window reconstructs itself; observed is its last row
            inp = np.asarray(inp, dtype=np.float32)
            return np.mean(np.square(self.predict(inp).reshape(inp.shape) - inp), axis=1)
        return np.square(self.predict(inp) - np.asarray(observed, dtype=np.float32))

    def score(self, inp: np.ndarray, observed: np.ndarray) -> np.ndarray:
        if self.classifier:  # the probability of an attack
            return self.predict(np.asarray(inp, dtype=np.float32))[:, 0].astype(np.float64)
        e = self.errors(inp, observed)
        return e.max(axis=1) if self.is_baseline else e.mean(axis=1)

    def _gradients(self, inp: tf.Tensor, observed: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            tape.watch(inp)
            # instances are independent: the gradient of the sum is each one's gradient
            out = self._call(inp)
            if self.classifier:
                loss = tf.reduce_sum(out[:, 0])
            elif self.window_model:
                target = tf.reshape(inp, [tf.shape(inp)[0], -1])
                loss = tf.reduce_sum(tf.reduce_mean(tf.square(out - target), axis=1))
            else:
                loss = tf.reduce_sum(tf.reduce_mean(tf.square(out - observed), axis=1))
        return tape.gradient(loss, inp)

    def gradients(self, inp: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """Gradient of each instance's score w.r.t. its input window, (n, L, d)."""
        if self.is_baseline:
            raise ValueError(f"{self.model_type} is not differentiable: SM, SG, IG, EG and SHAP need a neural "
                             "detector (use MSE, LEMNA, LEMNA-FUNG)")
        inp = np.asarray(inp, dtype=np.float32)
        observed = np.broadcast_to(np.asarray(observed, dtype=np.float32), (len(inp), inp.shape[-1]))
        outs = [self._grad_fn(tf.constant(inp[i:i + self.batch]), tf.constant(observed[i:i + self.batch])).numpy()
                for i in range(0, len(inp), self.batch)]
        return np.concatenate(outs, axis=0)

    # ------------------------------------------------------------------ methods
    def explain(self, method: str, inp: np.ndarray, observed: np.ndarray, **kw) -> np.ndarray:
        """Attributions of ``n`` instances: (n, d) for MSE, (n, L, d) otherwise."""
        fn = {"MSE": self.mse, "SM": self.saliency, "SG": self.smoothgrad, "IG": self.integrated_gradients,
              "EG": self.expected_gradients, "LEMNA": self.lemna, "LEMNA-FUNG": self.lemna_fung,
              "SHAP": self.shap, "SHATS": self.shats, "CONDATTR": self.condattr, "FM": self.fm,
              "STAGNN": self.stagnn,
              "VALUE": self.value, "ZSCORE": self.zscore, "RANDOM": self.random}.get(method)
        if method in SERIES_METHODS:
            raise ValueError(f"{method} needs the series: attribution.lookback.explain or explain_rows")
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

    def lemna(self, inp, observed, samples: int = 500, components: int = 6, max_iter: int = 20,
              output: str = "contribution"):
        """LEMNA (Guo et al., CCS 2018) of the anomaly score: attribution/lemna.py."""
        from .lemna import lemna
        out = np.empty_like(inp)
        for i in range(len(inp)):
            obs = observed[i]
            out[i] = lemna(lambda xs: self.score(xs, np.broadcast_to(obs, (len(xs), inp.shape[-1]))),
                           inp[i], samples=samples, components=components, max_iter=max_iter, rng=self.rng,
                           output=output)
        return out

    def lemna_fung(self, inp, observed, samples: int = 100, noise: float = 0.05):
        """Legacy: what Fung et al.'s code calls LEMNA. Gaussian perturbations of the
        input, the squared errors of all features regressed on them with
        ``fung_gflasso`` (their pygflasso call), the coefficients of the top-error
        feature. Kept to reproduce the paper; it is proportional to the input values and
        does not explain the detector (attribution/README.md)."""
        out = np.empty_like(inp)
        for i in range(len(inp)):
            top = int(np.argmax(self.errors(inp[i][None], observed[i][None])[0]))
            pert = inp[i][None] + noise * self.rng.standard_normal((samples,) + inp[i].shape).astype(np.float32)
            errors = self.errors(pert, np.broadcast_to(observed[i], (samples, inp.shape[-1])))
            coef = fung_gflasso(pert.reshape(samples, -1), errors)[:-1, top]
            out[i] = coef.reshape(inp[i].shape)
        return out

    def _stats(self, d):
        mean = np.zeros(d, np.float32) if self.mean is None else np.asarray(self.mean, np.float32)
        std = np.ones(d, np.float32) if self.std is None else np.asarray(self.std, np.float32)
        return mean, np.where(std > 0, std, 1.0).astype(np.float32)

    def value(self, inp, observed):
        mean, std = self._stats(inp.shape[-1])
        return (inp - mean) / std

    def zscore(self, inp, observed):
        mean, std = self._stats(observed.shape[-1])
        return np.abs(observed - mean) / std

    def random(self, inp, observed):
        return self.rng.random((len(inp), inp.shape[-1])).astype(np.float32)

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

    # ------------------------------------------------------------------ later work
    def context(self, inp: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """What the score of one instance depends on, (C, d): its input window and its
        observed row (C = L + 1), or the window alone when it ends at the scored row."""
        if self.ends_at_row:
            return np.asarray(inp, dtype=np.float32)
        return np.concatenate([inp, np.asarray(observed, dtype=np.float32)[None]], axis=0)

    def contexts(self, x: np.ndarray, rows: Sequence[int]) -> np.ndarray:
        """The contexts (n, C, d) of the scored ``rows`` of ``x``."""
        rows = np.asarray(rows, dtype=np.int64)
        if self.ends_at_row:
            return self.inputs(x, rows)
        return np.concatenate([self.inputs(x, rows), np.asarray(x[rows], dtype=np.float32)[:, None, :]], axis=1)

    def context_score(self, ctx: np.ndarray) -> np.ndarray:
        """The anomaly score of contexts (n, C, d)."""
        if self.ends_at_row:
            return self.score(ctx, ctx[:, -1])
        return self.score(ctx[:, :-1], ctx[:, -1])

    def shats(self, inp, observed):
        from .shats import explain
        return explain(self, inp, observed)

    def condattr(self, inp, observed):
        from .condattr import explain
        return explain(self, inp, observed)

    def fm(self, inp, observed, **kw):
        from .fm import explain
        return explain(self, inp, observed, **kw)

    def stagnn(self, inp, observed):
        from .stagnn import explain
        return explain(self, inp, observed)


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
    against pygflasso to rounding (largest eigenvalue from X X', the same number).
    Used only by the legacy method LEMNA-FUNG."""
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
    out = {}
    for m in methods:
        if m in SERIES_METHODS:
            from .lookback import explain as lookback
            out[m] = lookback(explainer, x, rows, m)
        else:
            out[m] = explainer.explain(m, inp, observed, **((options or {}).get(m, {})))
    return out
