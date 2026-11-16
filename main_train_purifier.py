#!/usr/bin/env python3
"""Train the window models of the MagNet and Defense-GAN purifiers (benign data only).

    python3 main_train_purifier.py SWAT-CLEAN --kind magnet     --out models/purifier_magnet_swat_v1
    python3 main_train_purifier.py SWAT-CLEAN --kind defensegan --out models/purifier_defensegan_swat_v1

  magnet      denoising autoencoder (MagNet's reformer, Meng & Chen 2017): input = window
              + Gaussian noise of std --noise, target = the window
  defensegan  VAE (its decoder is the generator Defense-GAN projects on; Samangouei et
              al. 2018 use a GAN, a VAE decoder is the stable stand-in used by Defense-VAE,
              Li & Ji 2019): loss = MSE + --beta x KL

Same data and split as the diffusion model (main_train_diffusion.py): the training
file standardised with the saved scaler, rows [0, int((n-1) 0.8)) for training and the
rest for validation, so no row that calibrates a detector is seen. Random windows of
--window rows; Adam; the weights with the lowest validation reconstruction error are
saved (weights.npz + config.json, read by purification.window_models.load_window_model).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from adversarial.io_utils import load_scaler, load_train_scaled
from data_loader import load_train_data
from main_train_diffusion import chronological_split, git_commit
from purification.window_models import WindowAE, save_window_model


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--kind", choices=["magnet", "defensegan"], required=True)
    ap.add_argument("--out", required=True, help="output folder (created; must not exist)")
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--latent-channels", type=int, default=8)
    ap.add_argument("--noise", type=float, default=0.1, help="magnet: std of the training input noise")
    ap.add_argument("--beta", type=float, default=1e-3, help="defensegan: KL weight (per latent value)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-windows", type=int, default=2048)
    ap.add_argument("--max-ratio", type=float, default=0.5,
                    help="exit 4 unless the validation MSE is below this fraction of the data variance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


def train(args, x_full: np.ndarray, sensor_cols) -> int:
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; choose a new folder (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    tf.random.set_seed(args.seed)
    n_rows, n_feat = x_full.shape
    split = chronological_split(n_rows)
    x_tr, x_val = x_full[:split], x_full[split:]
    if len(x_tr) < args.window or len(x_val) < args.window:
        raise SystemExit("not enough rows for the requested window")
    print(f"{args.dataset}: {n_rows} rows x {n_feat} features; train rows [0, {split}), validation "
          f"[{split}, {n_rows}); kind {args.kind}", flush=True)
    model = WindowAE(n_feat, args.channels, args.latent_channels, variational=args.kind == "defensegan", seed=args.seed)
    variables = model.variables_list
    m_state = [tf.Variable(tf.zeros_like(v), trainable=False) for v in variables]
    v_state = [tf.Variable(tf.zeros_like(v), trainable=False) for v in variables]
    step_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    x_tr_tf = tf.constant(x_tr, tf.float32)
    offsets = tf.range(args.window, dtype=tf.int64)
    max_start = len(x_tr) - args.window + 1
    b1, b2 = 0.9, 0.999

    def losses(x0, noisy: bool):
        if args.kind == "magnet":
            x_in = x0 + args.noise * tf.random.normal(tf.shape(x0)) if noisy else x0
            rec = model.reconstruct(x_in)
            return tf.reduce_mean(tf.square(rec - x0)), tf.constant(0.0)
        mu, logvar = model.encode(x0)
        z = mu + tf.exp(0.5 * logvar) * tf.random.normal(tf.shape(mu)) if noisy else mu
        rec = model.generate(z, tf.shape(x0)[1])
        kl = 0.5 * tf.reduce_mean(tf.exp(logvar) + tf.square(mu) - 1.0 - logvar)
        return tf.reduce_mean(tf.square(rec - x0)), kl

    @tf.function
    def train_step():
        starts = tf.random.uniform([args.batch], 0, max_start, dtype=tf.int64)
        x0 = tf.gather(x_tr_tf, starts[:, None] + offsets[None, :])
        with tf.GradientTape() as tape:
            mse, kl = losses(x0, True)
            loss = mse + args.beta * kl
        grads = tape.gradient(loss, variables)
        grads, _ = tf.clip_by_global_norm(grads, 1.0)
        step_var.assign_add(1)
        step = tf.cast(step_var, tf.float32)
        for var, g, m, v in zip(variables, grads, m_state, v_state):
            m.assign(b1 * m + (1 - b1) * g)
            v.assign(b2 * v + (1 - b2) * tf.square(g))
            var.assign_sub(args.lr * (m / (1 - tf.pow(b1, step))) / (tf.sqrt(v / (1 - tf.pow(b2, step))) + 1e-8))
        return mse, kl

    starts = np.linspace(0, len(x_val) - args.window, args.val_windows).astype(np.int64)
    val = np.stack([x_val[s:s + args.window] for s in starts]).astype(np.float32)
    variance = float(np.mean(np.var(val.reshape(-1, n_feat), axis=0)))

    def validate():
        errs = [float(losses(tf.constant(val[i:i + 256]), False)[0]) for i in range(0, len(val), 256)]
        return float(np.mean(errs))

    best = dict(mse=math.inf, step=0, weights=None)
    log = open(out / "train_log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "train_mse", "train_kl", "val_mse", "seconds"])
    started = time.time()
    run_mse, run_kl = [], []
    for it in range(1, args.steps + 1):
        mse, kl = train_step()
        run_mse.append(float(mse))
        run_kl.append(float(kl))
        if not math.isfinite(run_mse[-1]):
            raise SystemExit(f"non-finite loss at step {it}")
        if it % args.eval_every == 0 or it == args.steps:
            vm = validate()
            writer.writerow([it, np.mean(run_mse), np.mean(run_kl), vm, time.time() - started])
            log.flush()
            print(f"step {it:>6d}  train mse {np.mean(run_mse):.5f} kl {np.mean(run_kl):.4f}  val mse {vm:.5f} "
                  f"(data variance {variance:.4f})  {time.time() - started:6.0f}s", flush=True)
            run_mse, run_kl = [], []
            if vm < best["mse"]:
                best = dict(mse=vm, step=it, weights=model.get_weights())
    log.close()
    model.set_weights(best["weights"])
    ratio = best["mse"] / variance
    ok = ratio < args.max_ratio
    meta = dict(kind=args.kind, dataset=args.dataset, sensor_cols=list(sensor_cols), n_rows=int(n_rows),
                split=int(split), train_rows=[0, int(split)], validation_rows=[int(split), int(n_rows)],
                training={k: v for k, v in vars(args).items() if k != "out"}, best_step=int(best["step"]),
                best_val_mse=float(best["mse"]), data_variance=variance,
                gate=dict(ratio=ratio, max_ratio=args.max_ratio, passed=ok),
                git_commit=git_commit(), tensorflow=tf.__version__, runtime_seconds=time.time() - started)
    save_window_model(str(out), model, meta)
    print(f"saved {out} (best step {best['step']}); GATE val mse / variance = {ratio:.3f} "
          f"(must be < {args.max_ratio}): {'PASSED' if ok else 'FAILED'}", flush=True)
    return 0 if ok else 4


def main():
    args = parse_args()
    scaler = load_scaler(args.dataset)
    _, sensor_cols = load_train_data(args.dataset, no_transform=True)   # writes nothing
    sensor_cols = [str(c) for c in sensor_cols]
    x_full = load_train_scaled(args.dataset, scaler, sensor_cols)
    sys.exit(train(args, x_full, sensor_cols))


if __name__ == "__main__":
    main()
