"""LEMNA (Guo, Mu, Xu, Su, Wang, Xing, CCS 2018), for the anomaly score of a detector.

Written from the paper (Sections 4.2-4.3 and Appendix A); no code of the authors is used.
To explain a detector's score s(x) at an input window x (L rows x d features):

1. **Samples.** N perturbed copies of x (default 500, the paper's N), each with a random
   number (uniform in 1..L*d) of randomly chosen cells "nullified", as LIME does; in the
   standardised units of this repository nullified means 0, the training mean. The
   original x is sample 0.
2. **Model.** A mixture of K linear regressions (default 6, the paper's K),
   y = sum_k pi_k (b_k + beta_k . x + e_k), e_k ~ N(0, sigma_k^2), fitted by EM
   (Appendix A): the E-step gives each sample its responsibilities z_ik (eq. 12), the
   M-step re-estimates pi_k and sigma_k^2 (eq. 13) and each beta_k by a weighted fused
   lasso (eq. 7): the coefficients of the same feature at adjacent rows are fused, the
   feature dependency of time series that the method is built for. The paper writes the
   fused lasso with a constraint sum |beta_j - beta_{j-1}| <= S; this uses the equivalent
   penalised form, lambda * sum |beta_{t,f} - beta_{t-1,f}|, with lambda = sqrt(n log p)
   (n samples of the component, p coefficients), the value of the third-party LEMNA code
   that calls R's genlasso::fusedlasso1d.
3. **Explanation.** The component that best approximates the local decision boundary
   at x, i.e. the one with the largest responsibility for x itself. The paper ranks the
   features by its coefficients ("the weights (or coefficients) in the linear model can
   be used to rank features"), for byte and binary features. Here the features are
   standardised readings of different typical size, so the attribution is coefficient x
   value (L x d): the change of the local model's score if that value were nullified,
   the quantity LIME's present/absent features measure (``output="coefficients"`` gives
   the paper's ranking quantity). On TEP this ranks the manipulated feature far higher
   than the coefficients alone.

The fused lasso is solved exactly by reparametrising each feature's coefficients as a
level plus increments (beta_{t,f} = a_f + sum_{s<=t} delta_{s,f}): the increments carry
the L1 penalty, the levels and the intercept are free and are partialled out, and the
remaining lasso is solved by coordinate descent (scikit-learn).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def nullified_samples(x: np.ndarray, samples: int, rng: np.random.Generator) -> np.ndarray:
    """``samples`` copies of x (L, d), each with a random number of random cells set to 0,
    preceded by x itself: (samples + 1, L, d)."""
    cells = x.size
    out = np.repeat(x[None], samples + 1, axis=0).reshape(samples + 1, cells)
    counts = rng.integers(1, cells + 1, size=samples)
    for i, m in enumerate(counts, start=1):
        out[i, rng.choice(cells, size=m, replace=False)] = 0.0
    return out.reshape((samples + 1,) + x.shape)


class FusedDesign:
    """The reparametrised design of samples X (n, L, d): free columns (per-feature level,
    plus the intercept) and penalised columns (increments t = 2..L of each feature)."""

    def __init__(self, x: np.ndarray):
        n, length, d = x.shape
        self.length, self.d = length, d
        rev = np.cumsum(x[:, ::-1, :], axis=1)[:, ::-1, :]          # sum_{t >= s} x_t, s = 1..L
        self.free = np.hstack([rev[:, 0, :], np.ones((n, 1))])      # levels a_f, intercept
        self.pen = rev[:, 1:, :].reshape(n, (length - 1) * d)       # increments delta_{s,f}, s >= 2

    def coefficients(self, levels: np.ndarray, increments: np.ndarray) -> np.ndarray:
        """beta (L, d) from the levels (d,) and the increments ((L-1) d,)."""
        inc = increments.reshape(self.length - 1, self.d)
        return levels[None, :] + np.vstack([np.zeros((1, self.d)), np.cumsum(inc, axis=0)])


def weighted_fused_lasso(design: FusedDesign, y: np.ndarray, weights: np.ndarray, lam: float):
    """argmin  1/2 sum_i w_i (y_i - b - beta . x_i)^2 + lam sum |beta_{t,f} - beta_{t-1,f}|.
    Returns (beta (L, d), intercept, fitted values)."""
    from sklearn.linear_model import Lasso

    keep = weights > 1e-8
    sw = np.sqrt(weights[keep])[:, None]
    free, pen, yy = design.free[keep] * sw, design.pen[keep] * sw, y[keep] * sw[:, 0]
    # partial out the free columns (exact for a penalty that does not involve them)
    q, _ = np.linalg.qr(free)
    proj = lambda a: a - q @ (q.T @ a)
    pen_r, y_r = proj(pen), proj(yy)
    if pen.shape[1] and lam > 0:
        # scikit-learn: (1/2m) ||y - Xw||^2 + alpha ||w||_1  ->  alpha = lam / m
        fit = Lasso(alpha=lam / len(yy), fit_intercept=False, max_iter=5000, tol=1e-4)
        fit.fit(pen_r, y_r)
        inc = fit.coef_
    elif pen.shape[1]:
        inc = np.linalg.lstsq(pen_r, y_r, rcond=None)[0]
    else:
        inc = np.zeros(0)
    levels_b = np.linalg.lstsq(free, yy - pen @ inc, rcond=None)[0]
    levels, intercept = levels_b[:-1], float(levels_b[-1])
    fitted = design.free @ levels_b + design.pen @ inc
    return design.coefficients(levels, inc), intercept, fitted


def fit_mixture(xs: np.ndarray, y: np.ndarray, components: int = 6, max_iter: int = 20, tol: float = 1e-4,
                lam: Optional[float] = None, rng: Optional[np.random.Generator] = None):
    """Mixture of ``components`` linear regressions with a fused lasso over the first axis
    of each sample (EM, Appendix A of the paper). xs (n, L, d), y (n,). Returns the
    coefficients (K, L, d), the intercepts (K,) and the responsibilities z (n, K)."""
    rng = np.random.default_rng(0) if rng is None else rng
    design = FusedDesign(np.asarray(xs, dtype=np.float64))
    y = np.asarray(y, dtype=np.float64)
    n, k = len(y), int(components)
    p = int(np.prod(xs.shape[1:]))
    z = rng.dirichlet(np.ones(k), size=n)                         # initial responsibilities
    betas = np.zeros((k,) + xs.shape[1:])
    intercepts = np.zeros(k)
    loglik_prev = -np.inf
    for _ in range(max_iter):
        # M-step (eq. 13 for pi and sigma^2, eq. 7 for beta)
        nk = z.sum(axis=0) + 1e-12
        pi = nk / n
        fitted = np.empty((n, k))
        sigma2 = np.empty(k)
        for c in range(k):
            lam_c = np.sqrt(nk[c] * np.log(max(p, 2))) if lam is None else lam
            betas[c], intercepts[c], fitted[:, c] = weighted_fused_lasso(design, y, z[:, c], lam_c)
            sigma2[c] = max(float(np.sum(z[:, c] * (y - fitted[:, c]) ** 2) / nk[c]), 1e-12 + 1e-6 * float(np.var(y)))
        # E-step (eq. 12)
        logp = np.log(pi)[None, :] - 0.5 * np.log(2 * np.pi * sigma2)[None, :] \
            - 0.5 * (y[:, None] - fitted) ** 2 / sigma2[None, :]
        top = logp.max(axis=1, keepdims=True)
        loglik = float(np.sum(top[:, 0] + np.log(np.exp(logp - top).sum(axis=1))))
        z = np.exp(logp - top)
        z /= z.sum(axis=1, keepdims=True)
        if abs(loglik - loglik_prev) <= tol * max(1.0, abs(loglik)):
            break
        loglik_prev = loglik
    return betas, intercepts, z


def lemna(score: Callable[[np.ndarray], np.ndarray], x: np.ndarray, samples: int = 500, components: int = 6,
          max_iter: int = 20, tol: float = 1e-4, lam: Optional[float] = None,
          rng: Optional[np.random.Generator] = None, output: str = "contribution") -> np.ndarray:
    """LEMNA attribution (L, d) of ``score`` (a function from inputs (n, L, d) to scores
    (n,)) at the input window x (L, d), from the mixture component with the largest
    responsibility for x (sample 0): coefficient x value ("contribution", default) or
    the coefficients ("coefficients")."""
    if output not in ("contribution", "coefficients"):
        raise ValueError(f"output {output!r}: contribution or coefficients")
    rng = np.random.default_rng(0) if rng is None else rng
    x = np.asarray(x, dtype=np.float64)
    xs = nullified_samples(x, samples, rng)
    y = np.asarray(score(xs.astype(np.float32)), dtype=np.float64)
    betas, _, z = fit_mixture(xs, y, components, max_iter, tol, lam, rng)
    beta = betas[int(np.argmax(z[0]))]
    return (beta * x if output == "contribution" else beta).astype(np.float32)
