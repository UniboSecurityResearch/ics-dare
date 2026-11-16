"""Checks of the phase-3 defense variants on synthetic data (no SWaT, no trained models).

1. Raw observation (calibrate --observed raw): with the identity purifier it is the
   undefended detector; through a denoiser the error is (prediction from the purified
   input - target row as observed)^2, the batched numpy Scorer equals the
   differentiable errors_tf, and the tape gradient (which now also flows through the
   unpurified target row) matches a finite difference.
2. Fixed operating point (calibrate --operating-point percentile|stored): the stored
   percentile and window, theta from the defended validation scores (percentile) or
   the stored theta (stored); t* = 0 still reproduces the stored detector.
3. calibrate end to end with the toy world: record and defense file names and fields,
   then attack (both goals) and per-attack detection of a raw-observation defense.

    python -m purification.tests.test_variants  (from the repository root)
"""

import argparse
import json
import os
import tempfile

import numpy as np
import tensorflow as tf

import main_purification as MP
import purification.attack as A
import purification.per_attack as PA
from purification.calibration import fixed_point, grid_search
from purification.denoiser import UNet1D
from purification.instances import Scorer, detector_input, errors_tf, make_geometry, window_index
from purification.purifier import Purifier, seed_pair
from purification.tests import test_attack_smoke as SM


def toy_models(d):
    ae = tf.keras.Sequential([tf.keras.Input((d,)), tf.keras.layers.Dense(8, activation="tanh"),
                              tf.keras.layers.Dense(d)])
    seq = tf.keras.Sequential([tf.keras.Input((12, d)), tf.keras.layers.Conv1D(8, 3, activation="tanh"),
                               tf.keras.layers.Flatten(), tf.keras.layers.Dense(d)])
    return ae, seq


def noisy_net(d):
    net = UNet1D(d, base_channels=16, seed=3)
    for v in net.variables_list:  # zero-initialised output layers -> make it non-trivial
        v.assign(v + 0.05 * tf.random.stateless_normal(v.shape, seed=[1, 2]))
    return net


def test_raw_observation():
    rng = np.random.default_rng(1)
    d, n = 5, 300
    series = rng.standard_normal((n, d)).astype(np.float32)
    ae, seq = toy_models(d)
    net = noisy_net(d)
    targets = np.arange(80, 260, 9)
    for model, mtype, hist in ((ae, "AE", None), (seq, "CNN", 12)):
        geom = make_geometry(mtype, hist, 0, 32, 2)
        win = tf.constant(series[window_index(targets, geom, n)])
        ident = Purifier(None, 0, 0)
        a = errors_tf(model, ident, win, geom, seed_pair(0)).numpy()
        b = errors_tf(model, ident, win, geom, seed_pair(0), raw_observed=True).numpy()
        assert np.array_equal(a, b), "identity purifier: the two observations are one detector"
        p = Purifier(net, 30, 5)
        seed = seed_pair(3)
        raw = errors_tf(model, p, win, geom, seed, raw_observed=True).numpy()
        inputs, _ = detector_input(p(win, seed).numpy(), geom)
        pred = np.asarray(model(inputs, training=False)).reshape(len(targets), -1)
        assert np.allclose(raw, (pred - series[targets]) ** 2, rtol=1e-5, atol=1e-6), mtype
        assert not np.allclose(raw, errors_tf(model, p, win, geom, seed).numpy(), rtol=1e-3), mtype
        # the batched numpy scorer: one batch, its seed is seed_pair(seed_base, 0)
        sc = Scorer(model, p, geom, batch=len(targets), raw_observed=True)
        e = sc.errors(series.astype(np.float64), targets, seed_base=5)
        ref = errors_tf(model, p, win, geom, seed_pair(5, 0), raw_observed=True).numpy()
        assert np.allclose(e, ref, rtol=1e-4, atol=1e-5), mtype
        e0 = Scorer(model, ident, geom, batch=64, raw_observed=True).errors(series.astype(np.float64), targets, 0)
        e1 = Scorer(model, ident, geom, batch=64).errors(series.astype(np.float64), targets, 0)
        assert np.array_equal(e0, e1)
        # gradient through both paths (purified input, raw target row)
        x = tf.constant(rng.standard_normal((6, geom.length, d)), tf.float32)
        direction = tf.constant(rng.standard_normal(x.shape), tf.float32)
        f = lambda z: tf.reduce_sum(errors_tf(model, p, z, geom, seed, raw_observed=True))
        with tf.GradientTape() as tape:
            tape.watch(x)
            val = f(x)
        g = tape.gradient(val, x)
        analytic = float(tf.reduce_sum(g * direction))
        h = 1e-2
        numeric = float((f(x + h * direction) - f(x - h * direction)) / (2 * h))
        rel = abs(analytic - numeric) / max(abs(numeric), 1e-6)
        assert rel < 2e-2, (mtype, analytic, numeric)
        # the target row gets the direct term -2 (pred - x_t) on top of the purifier path
        with tf.GradientTape() as tape:
            tape.watch(x)
            vp = tf.reduce_sum(errors_tf(model, p, x, geom, seed))
        g_pur = tape.gradient(vp, x)
        assert not np.allclose(g.numpy()[:, geom.target_pos], g_pur.numpy()[:, geom.target_pos], atol=1e-4)
        print(f"{mtype}: raw observation = (f(P(W)) - W[p])^2, scorer = errors_tf, "
              f"directional derivative tape {analytic:.5f} finite difference {numeric:.5f} (rel {rel:.1e})")


def test_fixed_point():
    rng = np.random.default_rng(4)
    val = rng.gamma(2.0, 1.0, 400)
    tune = rng.gamma(2.0, 1.0, 600)
    tl = np.zeros(600, int)
    tl[200:260] = 1
    tune[200:260] += 6
    final = rng.gamma(2.0, 1.0, 500)
    fl = np.zeros(500, int)
    fl[100:180] = 1
    final[100:180] += 6
    g = grid_search(val, tune, tl, final, fl, "AE", [0.99], [5], "F1", None)
    f = fixed_point(val, tune, tl, final, fl, "AE", 0.99, 5)
    for k in ("percentile", "window", "theta", "tune_selection_value", "tune_fpr"):
        assert np.isclose(g[k], f[k]), k
    assert g["final"] == f["final"] and g["tune"] == f["tune"]
    s = fixed_point(val, tune, tl, final, fl, "AE", 0.99, 5, theta=1.234)
    assert s["theta"] == 1.234 and s["percentile"] == 0.99 and s["window"] == 5
    print("fixed operating point: equals the grid search restricted to that point; stored theta kept")


def cal_args(tmp, out, *extra):
    argv = ["calibrate", "--model-dir", "toy", "--diffusion", "toy", "--context", "16", "--lookahead", "2",
            "--steps", "4", "--batch", "64", "--draws", "2", "--out", os.path.join(tmp, out)] + list(extra)
    return MP.parse_args(argv)


def test_calibrate_and_attack():
    tf.random.set_seed(0)
    world = SM.fake_world()
    x_train, x_test, y, cols, ae, net = world
    with tempfile.TemporaryDirectory() as tmp:
        SM.install(world, tmp)
        params = dict(threshold_percentile=0.5, best_window=1, best_theta=1.0, final_f1=0.0)  # placeholder
        MP.load_detector = lambda d: (ae, "AE", None, params, "AE-toy")
        MP.load_data, MP.build_splits, MP.load_purifier = A.load_data, A.build_splits, A.load_purifier
        MP.actuator_indices = lambda c: [5]
        # the toy detector's "stored" values = its own t* = 0 grid search
        assert MP.calibrate(cal_args(tmp, "c0", "--t-star", "0")) == 3   # placeholder: not reproduced
        with open(os.path.join(tmp, "c0", "tstar0000_k000_ddpm.json")) as fd:
            sel = json.load(fd)["selection"]
        params.update(threshold_percentile=sel["percentile"], best_window=sel["window"],
                      best_theta=sel["theta"], final_f1=sel["final"]["f1"])
        print(f"toy stored detector: percentile {sel['percentile']} window {sel['window']} theta {sel['theta']:.5f}")
        runs = {
            "search": (),
            "raw": ("--observed", "raw"),
            "raw_keep": ("--observed", "raw", "--keep-actuators"),
            "pct": ("--operating-point", "percentile"),
            "stored": ("--operating-point", "stored"),
        }
        dfn = {}
        for name, extra in runs.items():
            assert MP.calibrate(cal_args(tmp, name, "--t-star", "0", "20", *extra)) == 0, name
            for t in (0, 20):
                a = MP.parse_args(["calibrate", "--model-dir", "x", "--out", "x", "--t-star", "0", *extra])
                tag = MP.calibration_tag(t, 0 if t == 0 else 4, "ddpm", a.keep_actuators, a.observed, a.operating_point)
                with open(os.path.join(tmp, name, f"defense_{tag}.json")) as fd:
                    dfn[name, t] = json.load(fd)
                assert dfn[name, t]["observed"] == a.observed and dfn[name, t]["operating_point"] == a.operating_point
        assert MP.calibration_tag(20, 4, "ddpm", True, "raw", "percentile") == "tstar0020_k004_ddpm_keepact_rawobs_oppct"
        for name in runs:   # t* = 0: every variant is the stored detector
            assert np.isclose(dfn[name, 0]["theta"], sel["theta"]) and dfn[name, 0]["window"] == sel["window"], name
        assert dfn["pct", 20]["window"] == sel["window"] and dfn["pct", 20]["percentile"] == sel["percentile"]
        assert dfn["stored", 20]["theta"] == sel["theta"] and dfn["stored", 20]["window"] == sel["window"]
        # percentile: theta is that quantile of the DEFENDED validation scores (calibrate's seeds)
        geom = make_geometry("AE", None, 0, 16, 2)
        sc = Scorer(ae, Purifier(net, 20, 4), geom, 64)
        val = sc.errors(x_train, np.arange(500, 600), seed_base=((0 * 1000 + 20) * 100 + 0) * 10 + 0).mean(axis=1)
        assert np.isclose(dfn["pct", 20]["theta"], np.quantile(val, sel["percentile"]), rtol=1e-6)
        assert not np.isclose(dfn["pct", 20]["theta"], sel["theta"], rtol=1e-3)
        sc_raw = Scorer(ae, Purifier(net, 20, 4), geom, 64, raw_observed=True)
        val_raw = sc_raw.errors(x_train, np.arange(500, 600), seed_base=((0 * 1000 + 20) * 100 + 0) * 10 + 0).mean(axis=1)
        assert not np.allclose(val, val_raw)
        print("calibrate: names, fields, t* = 0 reproduction and fixed operating points checked")
        # attacks on the raw-observation defenses, both goals, and per-attack detection
        common = dict(split="final", max_targets=60, epsilon_range_fraction=0.3, protect_actuators=True,
                      iterations=4, eval_draws=2, trace_every=2, attack_batch=16, eot=2)
        for name in ("raw", "raw_keep"):
            tag = MP.calibration_tag(20, 4, "ddpm", name == "raw_keep", "raw")
            path = os.path.join(tmp, name, f"defense_{tag}.json")
            for goal in ("evasion", "false_alarm"):
                status, out = SM.run(tmp, f"att_{name}_{goal}", defense=path, goal=goal, **common)
                p, s = SM.check_per_target(out)
                assert status == 0 and s["defense"]["observed"] == "raw", (name, goal)
                print(f"attack {name:<8} {goal:<11} clean {s['clean']['flagged_mean']:.3f} -> "
                      f"{s['reported']['flagged_mean']:.3f}")
        ap = argparse.ArgumentParser()
        PA.add_per_attack_args(ap)
        for opt, default in (("--out", None), ("--batch", 64), ("--dataset", "SWAT-CLEAN"), ("--model-dir", "toy")):
            ap.add_argument(opt, default=default, **({"type": int} if opt == "--batch" else {}))
        paths = [os.path.join(tmp, "raw", f"defense_{MP.calibration_tag(t, 0 if t == 0 else 4, 'ddpm', False, 'raw')}.json")
                 for t in (0, 20)]
        args = ap.parse_args(["--defense", *paths, "--eval-draws", "2", "--out", os.path.join(tmp, "per_attack")])
        assert PA.run_per_attack(args) == 0
        with open(os.path.join(tmp, "per_attack", "per_attack.csv")) as fd:
            head = fd.readline().strip().split(",")
        assert "observed" in head and "operating_point" in head
        print("attacks and per-attack detection of the raw-observation defenses ran")


def test_calibrate_other_purifiers():
    """calibrate with the purifiers of purification.purifiers: the file names are those the
    phase-3 launcher builds (tag() in slurm/purification_phase3.sh), level 0 reproduces the
    stored detector, and the defense records rebuild the same purifier."""
    import subprocess
    from purification.common import purifier_for_defense
    from purification.purifiers import build_purifier
    tf.random.set_seed(0)
    world = SM.fake_world()
    x_train, x_test, y, cols, ae, net = world
    with tempfile.TemporaryDirectory() as tmp:
        SM.install(world, tmp)
        params = dict(threshold_percentile=0.5, best_window=1, best_theta=1.0, final_f1=0.0)
        MP.load_detector = lambda d: (ae, "AE", None, params, "AE-toy")
        MP.load_data, MP.build_splits, MP.load_purifier = A.load_data, A.build_splits, A.load_purifier
        MP.actuator_indices = lambda c: [5]
        rng = x_train.max(0) - x_train.min(0)
        MP.purifier_from_spec = lambda kind, level, keep_channels=None, options=None, **kw: build_purifier(
            kind, level, denoiser=net, feat_range=rng, keep_channels=keep_channels, options=options,
            groups=[list(range(len(cols) // 2)), list(range(len(cols) // 2, len(cols)))])
        MP.calibrate(cal_args(tmp, "c0", "--t-star", "0"))
        with open(os.path.join(tmp, "c0", "tstar0000_k000_ddpm.json")) as fd:
            sel = json.load(fd)["selection"]
        params.update(threshold_percentile=sel["percentile"], best_window=sel["window"], best_theta=sel["theta"],
                      final_f1=sel["final"]["f1"])
        launcher = os.path.join(os.path.dirname(MP.__file__), "slurm", "purification_phase3.sh")
        src = open(launcher).read()
        funcs = src[src.index("kof() {"):src.index("if [[ \"$MODE\" == \"queue\" ]]")]
        for kind, levels, variant, extra in (("smooth", ["0", "3"], "AB", ["--keep-actuators", "--observed", "raw"]),
                                             ("quantize", ["0", "0.05"], "plain", []),
                                             ("score", ["0", "20"], "A", ["--observed", "raw", "--purifier-opt", "n_langevin=2"]),
                                             ("stageimpute", ["0", "1000"], "A",
                                              ["--observed", "raw", "--purifier-opt", "steps=2", "resample=2"])):
            out = f"{kind}_{variant}"
            assert MP.calibrate(cal_args(tmp, out, "--purifier", kind, "--levels", *levels, *extra)) == 0, kind
            for lv in levels:
                tag = subprocess.check_output(["bash", "-c", f"STEPS=10; {funcs}\ntag {kind} {lv} {variant}"], text=True)
                assert os.path.exists(os.path.join(tmp, out, f"defense_{tag}.json")), (kind, lv, tag)
                assert os.path.exists(os.path.join(tmp, out, f"{tag}.json")), (kind, lv, tag)
                with open(os.path.join(tmp, out, f"defense_{tag}.json")) as fd:
                    dfn = json.load(fd)
                assert dfn["purifier_kind"] == kind and float(dfn["level"]) == float(lv)
                if float(lv) == 0:
                    ok, _ = A.reproduction_ok(os.path.join(tmp, out, f"{tag}.json"), params=params)
                    assert ok, (kind, "level 0 must reproduce the stored detector")
                elif kind not in ("score", "stageimpute"):   # these need the trained denoiser: built by the patched spec above
                    p = purifier_for_defense(dfn, cols, x_train)
                    assert p.kind == kind and p.level == float(lv) and bool(p.keep_channels) == ("B" in variant)
            print(f"calibrate --purifier {kind} {variant}: names match the launcher, level 0 reproduces")
        try:   # stage imputation compared with its own output would remove the anomaly from the score
            MP.calibrate(cal_args(tmp, "si_plain", "--purifier", "stageimpute", "--levels", "1000"))
        except SystemExit:
            pass
        else:
            raise AssertionError("stageimpute accepted without --observed raw")


if __name__ == "__main__":
    test_raw_observation()
    test_fixed_point()
    test_calibrate_and_attack()
    test_calibrate_other_purifiers()
    print("ALL VARIANT TESTS PASSED")
