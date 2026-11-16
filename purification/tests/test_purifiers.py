"""Checks of the purification methods (purification.purifiers) on synthetic windows.

For every method: level 0 is the identity; the output has the input's shape and is
finite; the kept channels (variant B) leave the purifier unchanged; the same seed
gives the same output and the stochastic methods differ across seeds; the exact
gradient is finite and, for the differentiable methods, matches a finite difference;
BPDA's backward pass is the identity. Method-specific: smoothing is a moving average,
quantization lands on the grid, the bounded purifier stays within its ball, the
Defense-GAN projection reaches a lower reconstruction error than a random latent.
Plus a few training steps of main_train_purifier.py and a save / load round trip.

    python -m purification.tests.test_purifiers  (from the repository root)
"""

import argparse
import os
import tempfile

import numpy as np
import tensorflow as tf

import main_train_purifier as MTP
from purification.denoiser import UNet1D
from purification.purifier import seed_pair
from purification import schedule as S
from purification.purifiers import build_purifier, feature_groups
from purification.window_models import WindowAE, load_window_model

D, L = 5, 24
KEEP = [1, 4]
OTHER = [0, 2, 3]
GROUPS = [[0, 1], [2], [3, 4]]


def toy_denoiser():
    net = UNet1D(D, base_channels=16, seed=3)
    for v in net.variables_list:
        v.assign(v + 0.05 * tf.random.stateless_normal(v.shape, seed=[1, 2]))
    return net


def make(kind, level, keep=None, **opt):
    feat_range = np.full(D, 4.0)
    model = None
    if kind in ("magnet", "defensegan"):
        model = WindowAE(D, channels=16, latent_channels=4, variational=kind == "defensegan", seed=1)
    den = toy_denoiser() if kind in ("diffpure", "score", "bounded", "stageimpute") else None
    return build_purifier(kind, level, denoiser=den, window_model=model, feat_range=feat_range,
                          keep_channels=keep, steps=4, options=opt, groups=GROUPS)


CASES = [("diffpure", 30, {}), ("smooth", 5, {}), ("quantize", 0.05, {}), ("score", 30, dict(n_langevin=3)),
         ("bounded", 0.05, dict(n_iter=4)), ("magnet", 1, {}), ("defensegan", 1, dict(restarts=2, iters=5)),
         ("stageimpute", 300, dict(steps=3, resample=2))]
DIFFERENTIABLE = ("diffpure", "smooth", "score", "magnet", "defensegan", "stageimpute")


def test_common():
    rng = np.random.default_rng(0)
    x = tf.constant(rng.standard_normal((3, L, D)), tf.float32)
    direction = tf.constant(rng.standard_normal(x.shape), tf.float32)
    for kind, level, opt in CASES:
        p0 = make(kind, 0, **opt)
        assert p0.identity and np.array_equal(p0(x, seed_pair(1)).numpy(), x.numpy()), kind
        p = make(kind, level, **opt)
        y1 = p(x, seed_pair(1)).numpy()
        assert y1.shape == x.shape and np.all(np.isfinite(y1)) and not np.allclose(y1, x.numpy()), kind
        assert np.array_equal(y1, p(x, seed_pair(1)).numpy()), kind
        differs = not np.allclose(y1, p(x, seed_pair(2)).numpy())
        assert differs == p.stochastic, (kind, differs, p.stochastic)
        pk = make(kind, level, keep=KEEP, **opt)
        yk = pk(x, seed_pair(1)).numpy()
        assert np.allclose(yk[..., KEEP], x.numpy()[..., KEEP], atol=1e-6), kind
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x)
            full = tf.reduce_sum(p(x, seed_pair(1), "full") ** 2)
            bpda = tf.reduce_sum(p(x, seed_pair(1), "bpda") ** 2)
        g = tape.gradient(full, x).numpy()
        gb = tape.gradient(bpda, x).numpy()
        assert np.all(np.isfinite(g)), kind
        assert np.allclose(gb, 2 * y1, rtol=1e-4, atol=1e-4), kind   # identity backward at the purified point
        if kind in DIFFERENTIABLE:
            f = lambda z: tf.reduce_sum(p(z, seed_pair(1)) ** 2)
            h = 1e-2
            num = float((f(x + h * direction) - f(x - h * direction)) / (2 * h))
            ana = float(tf.reduce_sum(g * direction))
            assert abs(ana - num) / max(abs(num), 1e-6) < 3e-2, (kind, ana, num)
        print(f"{kind:<10} level {level:<5g}: shape, identity at 0, kept channels, seeds "
              f"({'stochastic' if p.stochastic else 'deterministic'}), gradients checked")


def test_specific():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, L, D)).astype(np.float32)
    y = make("smooth", 3)(tf.constant(x)).numpy()
    assert np.allclose(y[:, 5], x[:, 4:7].mean(axis=1), atol=1e-6)
    q = make("quantize", 0.05)
    yq = q(tf.constant(x)).numpy()
    step = 0.05 * 4.0
    assert np.allclose(yq / step, np.round(yq / step), atol=1e-4)
    b = make("bounded", 0.05, n_iter=6)
    yb = b(tf.constant(x)).numpy()
    assert np.all(np.abs(yb - x) <= 0.05 * 4.0 + 1e-5) and np.abs(yb - x).max() > 0.1
    vae = WindowAE(D, channels=16, latent_channels=4, variational=True, seed=1)
    xt = tf.constant(x)
    z = tf.random.stateless_normal(tf.concat([[2], vae.latent_shape(L)], 0), seed=[3, 4])
    rand_err = float(tf.reduce_mean(tf.square(vae.generate(z, L) - xt)))
    proj = build_purifier("defensegan", 1, window_model=vae, options=dict(restarts=3, iters=40, lr=0.1))
    proj_err = float(tf.reduce_mean(tf.square(proj(xt, seed_pair(0)) - xt)))
    assert proj_err < rand_err, (proj_err, rand_err)
    print(f"smoothing = moving average, quantization on its grid, bounded within its ball, projection error "
          f"{proj_err:.3f} < random latent {rand_err:.3f}")


def correlated_eps(cov):
    """Exact noise predictor for rows x ~ N(0, cov), independent in time: the score of
    p_t = N(0, ab cov + (1 - ab) I) is -inv(cov_t) x and eps = -sqrt(1 - ab) score."""
    ab = S.alpha_bars()
    eye = np.eye(len(cov))

    def eps_fn(x, t_vec, training=False):
        a = float(ab[int(t_vec[0])])
        m = tf.constant(np.sqrt(1.0 - a) * np.linalg.inv(a * cov + (1.0 - a) * eye), x.dtype)
        return tf.einsum("bld,de->ble", x, m)
    return eps_fn


def test_stage_imputation():
    cols = ["FIT101", "LIT101", "P101", "AIT201", "FIT301", "MV302"]
    assert feature_groups(cols) == [[0, 1, 2], [3], [4, 5]]
    assert feature_groups(["1_MV_001_STATUS", "2A_AIT_001_PV", "2_FIT_001_PV", "3_LT_001_PV"]) == [[0], [1, 2], [3]]
    for bad in (["FIT101", "LEVEL"], ["FIT101", "LIT102"]):
        try:
            feature_groups(bad)
        except ValueError:
            continue
        raise AssertionError("bad groups accepted")
    # no path from a stage's own readings to its imputed values (start from pure noise),
    # while the readings of the other stages do reach them
    rng = np.random.default_rng(5)
    x = tf.constant(rng.standard_normal((2, L, D)), tf.float32)
    p = make("stageimpute", S.T_DEFAULT, steps=3)
    for g in GROUPS:
        with tf.GradientTape() as tape:
            tape.watch(x)
            out = tf.reduce_sum(tf.gather(p(x, seed_pair(3)), g, axis=-1) ** 2)
        grad = tape.gradient(out, x).numpy()
        others = [j for j in range(D) if j not in g]
        assert np.all(grad[..., g] == 0) and np.abs(grad[..., others]).max() > 0, g
    # variant B: a kept channel is known in every pass and leaves unchanged
    pk = make("stageimpute", S.T_DEFAULT, keep=[1], steps=3)
    assert pk.groups == [[0], [2], [3, 4]]
    # the imputation follows the other stages: rows ~ N(0, cov), channels 0 and 1 (two
    # stages) correlated 0.9, channel 2 independent; exact noise predictor
    cov = np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]])
    data = (rng.standard_normal((64, 32, 3)) @ np.linalg.cholesky(cov).T).astype(np.float32)
    res = {}
    for name, opt in (("plain", dict(steps=50)), ("resample 4", dict(steps=50, resample=4)),
                      ("5 samples", dict(steps=50, samples=5))):
        imp = build_purifier("stageimpute", S.T_DEFAULT, denoiser=correlated_eps(cov), groups=[[0], [1], [2]],
                             options=opt)
        y = imp(tf.constant(data), seed_pair(9)).numpy()
        corr = np.corrcoef(y[..., 0].ravel(), data[..., 1].ravel())[0, 1]
        mse0 = float(np.mean((y[..., 0] - data[..., 0]) ** 2))
        mse2 = float(np.mean((y[..., 2] - data[..., 2]) ** 2))
        res[name] = (corr, mse0, mse2)
        print(f"stage imputation ({name}): corr(imputed ch0, observed ch1) {corr:.3f} (exact conditional 0.90 "
              f"for a sample), error on the correlated channel {mse0:.3f} (conditional sample 0.38, mean 0.19, "
              f"unrelated 2), on the independent one {mse2:.3f}")
    assert res["resample 4"][0] > 0.6 and res["resample 4"][1] < 1.0, res
    assert res["5 samples"][1] < res["plain"][1], res
    # an attacker who makes ITS stage look normal on its own (channel 0 replayed from other rows)
    # is exposed by the stage that still measures the plant (channel 1)
    imp = build_purifier("stageimpute", S.T_DEFAULT, denoiser=correlated_eps(cov), groups=[[0], [1], [2]],
                         options=dict(steps=50, resample=4, samples=3))
    replay = data.copy()
    replay[..., 0] = data[::-1, :, 0]
    score = lambda w: np.mean((imp(tf.constant(w), seed_pair(11)).numpy() - w) ** 2, axis=(1, 2))
    clean, concealed = score(data), score(replay)
    assert concealed.mean() > 1.5 * clean.mean(), (clean.mean(), concealed.mean())
    print(f"replayed stage: imputation error {concealed.mean():.3f} against {clean.mean():.3f} on consistent rows "
          f"(each replayed row is marginally normal)")


def test_training():
    rng = np.random.default_rng(2)
    t = np.arange(3000)[:, None]
    x = np.sin(t / 30.0 + np.arange(D)[None, :]) + 0.05 * rng.standard_normal((3000, D))
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("magnet", "defensegan"):
            out = os.path.join(tmp, kind)
            args = MTP.parse_args(["TOY", "--kind", kind, "--out", out, "--window", "32", "--steps", "300",
                                   "--batch", "16", "--channels", "16", "--latent-channels", "4",
                                   "--eval-every", "100", "--val-windows", "64", "--max-ratio", "0.9"])
            status = MTP.train(args, x, [f"S{i}" for i in range(D)])
            model, cfg = load_window_model(out)
            assert cfg["kind"] == kind and cfg["model"]["variational"] == (kind == "defensegan")
            assert status == 0, f"{kind}: gate failed ({cfg['gate']})"
            p = build_purifier(kind, 1, window_model=model, options=(dict(restarts=2, iters=10) if kind == "defensegan" else {}))
            w = tf.constant(x[None, 2600:2632].astype(np.float32))
            assert p(w, seed_pair(0)).shape == w.shape
            print(f"train {kind}: val mse / variance {cfg['gate']['ratio']:.3f}, saved and reloaded")


if __name__ == "__main__":
    tf.random.set_seed(0)
    test_common()
    test_specific()
    test_stage_imputation()
    test_training()
    print("ALL PURIFIER TESTS PASSED")
