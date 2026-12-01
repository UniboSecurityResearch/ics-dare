"""Checks of the concealment attacks (Erba et al.) and of the evaluation of a defense against
them (purification.concealment_eval)
on synthetic data with SWaT-like feature names (no SWaT, no trained models).

  * attack runs are matched to the attack table and its stages; the controlled
    features of each mode are the right ones;
  * black-box replay / autoencoder change only the attack rows and only the controlled
    features, replay the recorded pre-attack rows, keep discrete states valid;
  * white-box (DIMVA 2023): only the current reading of each step, only controlled
    features, within the training range; causal (the result up to row t does not
    depend on the rows after t, also against a purifier with look-ahead); against the
    undefended detector it hides the attacks; against a defended detector (DiffPure,
    sensors-only smoothing with the raw observation) it runs end to end;
  * `evaluate` writes consistent summaries; the CLI parses the task lines.

    python -m purification.tests.test_concealment_eval  (from the repository root)
"""

import argparse
import csv
import json
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

import main_purification as MP
import purification.concealment_eval as E
from purification.calibration import Splits
from purification.denoiser import UNet1D
from purification.instances import Scorer, make_geometry
from purification.purifier import Purifier

COLS = ["FIT101", "LIT101", "MV101", "P101", "FIT301", "LIT301", "P302", "AIT501"]
D, N_TRAIN, N_TEST, TUNE = len(COLS), 800, 900, 450
TABLE = [(101, 600, 680, "LIT101"), (102, 750, 790, "P302/LIT301")]
ACT = [2, 3, 6]


def world():
    rng = np.random.default_rng(0)

    def series(n, phase):
        t = np.arange(n)[:, None] + phase
        x = np.zeros((n, D))
        x[:, [0, 1, 4, 5, 7]] = np.sin(t / 20.0 + np.array([0, 0.3, 1, 1.3, 2])) + 0.05 * rng.standard_normal((n, 5))
        x[:, ACT] = (np.sin(t / 20.0 + np.array([0.1, 0.2, 1.1])) > 0).astype(float)
        return x
    x_train = series(N_TRAIN, 0)
    x_test = series(N_TEST, 7)
    y = np.zeros(N_TEST, int)
    for _, s, e, _ in TABLE:
        y[s:e] = 1
    x_test[600:680, [0, 1]] += 2.5           # stage 1 sensors
    x_test[750:790, 5] += 2.0                # LIT301
    x_test[750:790, 6] = 1 - x_test[750:790, 6]   # P302 flipped
    ae = tf.keras.Sequential([tf.keras.Input((D,)), tf.keras.layers.Dense(4, activation="tanh"), tf.keras.layers.Dense(D)])
    ae.compile("adam", "mse")
    ae.fit(x_train, x_train, epochs=60, verbose=0)
    net = UNet1D(D, base_channels=16, seed=3)
    return x_train, x_test, y, ae, net


def install(w, params):
    x_train, x_test, y, ae, net = w
    E.SWAT_ATTACKS = TABLE
    E.load_data = lambda ds: (x_train, x_test, y, COLS)
    E.load_detector = lambda d: (ae, "AE", None, params, "AE-toy")

    def splits(ds, xtr, xte, yte, geom):
        first = geom.first_target
        tl, fl = np.arange(first, TUNE), np.arange(first, N_TEST - TUNE)
        return Splits(x_train=xtr, val_targets=np.arange(600, 800), x_test=xte, tune_targets=tl, tune_labels=yte[tl],
                      final_targets=TUNE + fl, final_labels=yte[TUNE + fl], tune_offset=0, final_offset=TUNE,
                      tune_len=TUNE, final_len=N_TEST - TUNE)
    E.build_splits = splits
    E.load_purifier = lambda diff, t, k, s, keep=None: (Purifier(net if t else None, t, k, s, keep_channels=keep), None)


def defense(tmp, name, theta, **kw):
    d = dict(model_dir="toy", model="AE-toy", model_type="AE", history=None, target_offset=0, context=16, lookahead=2,
             diffusion="toy", t_star=0, steps=4, sampler="ddpm", keep_actuators=False, theta=theta, window=3,
             percentile=0.99, calibration="x")
    d.update(kw)
    path = os.path.join(tmp, f"defense_{name}.json")
    with open(path, "w") as fd:
        json.dump(d, fd)
    return path


def evaluate_args(tmp, name, dfn, **kw):
    argv = ["evaluate", "--model-dir", "toy", "--defense", dfn, "--out", os.path.join(tmp, name), "--batch", "64"]
    for k, v in kw.items():
        argv.append("--" + k.replace("_", "-"))
        if isinstance(v, (list, tuple)):
            argv += [str(x) for x in v]
        elif v is not True:
            argv.append(str(v))
    return MP.parse_args(argv)


def read(out):
    with open(os.path.join(out, "summary.json")) as fd:
        s = json.load(fd)
    with open(os.path.join(out, "per_run.csv")) as fd:
        return s, list(csv.DictReader(fd))


def test_runs_and_masks():
    y = np.zeros(450, int)
    y[150:230] = 1
    y[300:340] = 1
    runs = E.attack_runs(y, 450, TABLE)
    assert [(r["doc"], r["stages"]) for r in runs] == [(101, [1]), (102, [3])]
    m_all = E.controlled_mask(runs[1], COLS, "stage-all")
    m_sen = E.controlled_mask(runs[1], COLS, "stage-sensors")
    assert [COLS[j] for j in np.flatnonzero(m_all)] == ["FIT301", "LIT301", "P302"]
    assert [COLS[j] for j in np.flatnonzero(m_sen)] == ["FIT301", "LIT301"]
    assert E.controlled_mask(runs[0], COLS, "all").all()
    assert E.stage_of("AIT504") == 5 and E.stage_of("UV401") == 4
    print("attack runs matched to the table; controlled features per mode checked")


def test_capture_window():
    m = np.zeros(1000, bool)
    m[300:350] = True     # an earlier attack
    m[600:680] = True
    m[700:740] = True     # starts 20 rows after the previous one
    assert E.capture_window(m, 600, 80, 0) == (520, 600)
    assert E.capture_window(m, 600, 80, 50) == (470, 550)          # ends a guard before the attack
    assert E.capture_window(m, 600, 200, 20) == (380, 580)         # fits after the previous attack + guard
    assert E.capture_window(m, 600, 220, 20) == (60, 280)          # does not: the stretch before it
    # the gap since the previous attack is too short: the stretch before that attack
    assert E.capture_window(m, 700, 40, 20) == (540, 580)
    assert E.capture_window(m, 700, 15, 0) == (685, 700)
    # nothing long enough: the usable part of the longest stretch (cyclic replay)
    assert E.capture_window(m, 600, 400, 10) == (0, 290)
    for a, b in (E.capture_window(m, s, n, g) for s in (300, 600, 700) for n in (10, 100, 500) for g in (0, 30)):
        assert a < b and not m[a:b].any()
    print("replay recording: normal rows only, guards respected, falls back to an earlier stretch")


def test_conceal(tmp, w):
    x_train, x_test, y, _, _ = w
    for attack in ("replay", "autoencoder"):
        out = os.path.join(tmp, "conceal_" + attack)
        args = MP.parse_args(["conceal", "--attack", attack, "--controlled", "stage-all", "--capture", "100", "--guard", "0",
                              "--ae-epochs", "20", "--out", out])
        assert E.run_conceal(args) == 0
        with np.load(os.path.join(out, "concealed.npz")) as z:
            rows, x_adv = z["rows"], z["x_adv"]
        assert set(rows) == set(range(600, 680)) | set(range(750, 790))
        diff = np.abs(x_adv - x_test[rows]) > 1e-9
        r1, r2 = rows < 700, rows >= 700
        assert not diff[r1][:, 4:].any() and not diff[r2][:, [0, 1, 2, 3, 7]].any()
        assert diff[r1][:, :2].any() and diff[r2][:, 5].any()
        for j in ACT:
            assert set(np.unique(x_adv[:, j])) <= set(np.unique(x_train[:, j]))
        if attack == "replay":
            # the 80 rows recorded right before the 80-row attack, replayed once
            assert np.allclose(x_adv[r1][:, :4], x_test[np.arange(520, 600)][:, :4])
        print(f"conceal {attack}: only attack rows and controlled features, discrete states valid")


def test_whitebox_and_eval(tmp, w):
    x_train, x_test, y, ae, net = w
    geom = make_geometry("AE", None, 0, 16, 2)
    val = Scorer(ae, Purifier(None, 0, 0), geom, 64).errors(x_train, np.arange(600, 800), 0).mean(axis=1)
    theta = float(np.quantile(val, 0.99))
    params = dict(best_theta=theta, best_window=3, threshold_percentile=0.99, final_f1=0.8)
    install(w, params)
    d0 = defense(tmp, "none", theta)
    d_dp = defense(tmp, "dp20", theta * 1.5, t_star=20)
    d_sm = defense(tmp, "smooth_raw_keep", theta, purifier_kind="smooth", level=3, keep_actuators=True,
                   observed="raw", sampler="smooth", steps=0)
    # no attack only
    assert E.run_evaluate(evaluate_args(tmp, "none", d0)) == 0
    s, pr = read(os.path.join(tmp, "none"))
    assert list(s["attacks"]) == ["none"] and s["attacks"]["none"]["flagged"] > 0.5 and len(pr) == 2
    # white box against the undefended detector hides the attacks
    assert E.run_evaluate(evaluate_args(tmp, "wb_und", d0, whitebox=["undefended"], controlled="all", wb_iters=60,
                                        full_final=True)) == 0
    s, pr = read(os.path.join(tmp, "wb_und"))
    tag = "whitebox_undefended_all"
    assert s["attacks"][tag]["flagged"] < 0.5 * s["attacks"]["none"]["flagged"], s["attacks"]
    # --full-final: IPAL metrics of the whole final split, clean and attacked
    ipal_clean = s["attacks"]["none"]["ipal_Detected-Scenarios-Percent"]
    ipal_wb = s["attacks"][tag]["ipal_Detected-Scenarios-Percent"]
    assert ipal_clean is not None and ipal_wb is not None and ipal_wb <= ipal_clean, (ipal_clean, ipal_wb)
    assert "ipal_eTaF1" in s["attacks"]["none"] and "ipal_FPA_std" in s["attacks"][tag]
    print(f"full final split: attacks detected {ipal_clean:.2f} -> {ipal_wb:.2f} (IPAL)")
    with np.load(os.path.join(tmp, "wb_und", tag + "_rows.npz")) as z:
        rows, x_adv = z["rows"], z["x_adv"]
    segs = s["attacks"][tag]["settings"]["segments"]
    assert all(any(a0 <= r < b0 for a0, b0 in segs) for r in rows), "only rows of the attack segments"
    assert np.all(x_adv >= x_train.min(0) - 1e-6) and np.all(x_adv <= x_train.max(0) + 1e-6)
    for j in ACT:
        assert set(np.unique(x_adv[:, j])) <= set(np.unique(x_train[:, j]))
    print(f"white box vs undefended: block rows flagged {s['attacks']['none']['flagged']:.3f} -> "
          f"{s['attacks'][tag]['flagged']:.3f}; rows, features, range checked")
    # stage-sensors: only the stage's sensors change
    assert E.run_evaluate(evaluate_args(tmp, "wb_sen", d0, whitebox=["undefended"], controlled="stage-sensors", wb_iters=30)) == 0
    with np.load(os.path.join(tmp, "wb_sen", "whitebox_undefended_stage-sensors_rows.npz")) as z:
        rows, x_adv = z["rows"], z["x_adv"]
    diff = np.abs(x_adv - x_test[rows]) > 0
    assert not diff[rows < 700][:, 2:].any() and not diff[rows >= 700][:, [0, 1, 2, 3, 6, 7]].any()
    # defended targets (DiffPure: stochastic, EOT; smoothing + raw observation + kept actuators),
    # with the concealed series and whole attacks in the same run
    conc = [os.path.join(tmp, f"conceal_{a}", "concealed.npz") for a in ("replay", "autoencoder")]
    for name, dfn in (("dp", d_dp), ("sm", d_sm)):
        a = evaluate_args(tmp, name, dfn, whitebox=["undefended", "defended"], concealed=conc, controlled="stage-all",
                      wb_iters=15, eot=2, eval_draws=2, whole_runs=True)
        assert E.run_evaluate(a) == 0
        s, pr = read(os.path.join(tmp, name))
        assert set(s["attacks"]) == {"none", "replay_stage-all", "autoencoder_stage-all",
                                     "whitebox_undefended_stage-all", "whitebox_defended_stage-all"}
        assert len(pr) == 2 * 5 and "whole_flagged" in pr[0] and s["eval_draws"] == (2 if name == "dp" else 1)
        print(f"{name}: " + ", ".join(f"{k} {v['flagged']:.3f}" for k, v in s["attacks"].items()))
    return theta


def test_causality(w, theta):
    """The white-box result up to row t does not depend on the rows after t."""
    x_train, x_test, y, ae, net = w
    geom = make_geometry("AE", None, 0, 16, 2)
    feat_range = (x_train.max(0) - x_train.min(0)).astype(np.float32)
    args = SimpleNamespace(wb_margin=None, eot=2, wb_step=0.05, wb_min_step=1e-3, wb_iters=10, wb_mode="minimal", seed=1)
    masks = np.ones((1, D), bool)
    for pur in (Purifier(None, 0, 0), Purifier(net, 20, 4)):
        tgt = E._TargetScore(ae, pur, geom, False, batch=1)
        seg = [(600, 640)]
        a, _ = E.whitebox_conceal(x_test, seg, masks, tgt, geom, theta, args, x_train.min(0), x_train.max(0), {}, feat_range,
                                  pur.stochastic)
        x2 = x_test.copy()
        x2[620:] += 1.0
        b, _ = E.whitebox_conceal(x2, seg, masks, tgt, geom, theta, args, x_train.min(0), x_train.max(0), {}, feat_range,
                                  pur.stochastic)
        assert np.allclose(a[:620], b[:620]), f"non-causal ({'defended' if pur.t_star else 'undefended'})"
        assert np.array_equal(a[:600], x_test[:600]), "rows before the segment changed"
    print("white box causal: rows up to t independent of the rows after t (also with look-ahead)")


def test_cli():
    for line in (["conceal", "--attack", "replay", "--out", "x"],
                 ["evaluate", "--model-dir", "m", "--defense", "d.json", "--whitebox", "undefended", "defended",
                  "--concealed", "a.npz", "b.npz", "--out", "x"],
                 ["calibrate", "--model-dir", "m", "--purifier", "score", "--levels", "0", "20", "--diffusion", "d",
                  "--purifier-opt", "n_langevin=5", "--out", "x"]):
        MP.parse_args(line)
    for bad in (["calibrate", "--model-dir", "m", "--purifier", "nope", "--levels", "1", "--out", "x"],):
        try:
            MP.parse_args(bad)
        except SystemExit:
            continue
        raise AssertionError("bad arguments accepted")
    print("CLI lines parsed")


if __name__ == "__main__":
    tf.random.set_seed(0)
    w = world()
    test_runs_and_masks()
    test_capture_window()
    test_cli()
    with tempfile.TemporaryDirectory() as tmp:
        x_train, x_test, y, ae, net = w
        install(w, dict(best_theta=1.0, best_window=3, threshold_percentile=0.99, final_f1=0.8))
        test_conceal(tmp, w)
        theta = test_whitebox_and_eval(tmp, w)
    test_causality(w, theta)
    print("ALL CONCEALMENT-EVALUATION TESTS PASSED")
