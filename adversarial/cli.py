"""Command-line interface. Identical flags/semantics to the former monolith so
existing commands keep working; `--attack` choices come from the attack registry.
"""

from __future__ import annotations

import argparse

from .attacks import ATTACK_CHOICES
from .constants import POINT_MODELS, SEQUENCE_MODELS
from data_loader import dataset_arg
from detector.store import BASELINE_MODELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "White-box and black-box adversarial attacks against reconstruction/"
            "prediction-based ICS anomaly detectors."
        ),
    )

    io = parser.add_argument_group("repository, model and data")
    io.add_argument(
        "--dataset",
        required=True,
        type=dataset_arg,
        help="BATADAL, SWAT, SWAT-CLEAN, WADI, WADI-CLEAN, HAI, TEP, BATADAL-2, BATADAL-2-WB or "
             "TEP:<manipulation> (data/README.md)",
    )
    io.add_argument(
        "--model-dir",
        default=None,
        help="Folder of a trained detector (models/<run>/): sets --model-path, --model-type, --history, "
             "--instance-threshold (best_theta), --detection-window (best_window) and --instance-score "
             "from its .json (detector/store.py). The way to name a detector; the options below are "
             "for models outside the repository's layout.",
    )
    io.add_argument(
        "--model-type",
        default=None,
        choices=sorted(POINT_MODELS | SEQUENCE_MODELS | set(BASELINE_MODELS)),
        help="Required without --model-dir.",
    )
    io.add_argument(
        "--model-path",
        default=None,
        help="Keras .h5/.keras/SavedModel path or a pickle exposing predict(). Required without --model-dir.",
    )
    io.add_argument(
        "--history",
        type=int,
        default=None,
        help=(
            "History length h used in training. Required for CNN/DNN/GRU/LSTM: the hist<h> "
            "of the model name (the 'history' of its .json); 1 for LIN; ignored for AE."
        ),
    )
    io.add_argument(
        "--target-offset",
        type=int,
        choices=[0, 1],
        default=0,
        help=(
            "0 (default): history X[i-h:i] -> target X[i], the alignment of every model "
            "trained by this repository's main_train.py (utils.reconstruction_errors_by_idxs; "
            "LIN is X[i-1] -> X[i]). 1: the original pwwl repository's alignment "
            "(target X[i+1]), only for models trained with it."
        ),
    )
    io.add_argument("--output-dir", default="outputs/adversarial_suite")
    io.add_argument("--seed", type=int, default=42)
    io.add_argument(
        "--prediction-batch-size",
        type=int,
        default=4096,
        help="Batch size for model evaluation and CorrShift queries.",
    )

    selection = parser.add_argument_group("target selection")
    mutually_exclusive = selection.add_mutually_exclusive_group()
    mutually_exclusive.add_argument(
        "--selection",
        choices=["all", "attack", "normal"],
        default="all",
        help="Select target timesteps using the repository test labels.",
    )
    mutually_exclusive.add_argument(
        "--start", type=int, default=None, help="First target timestep, inclusive."
    )
    selection.add_argument(
        "--end", type=int, default=None, help="Last target timestep, exclusive."
    )
    selection.add_argument(
        "--max-targets",
        type=int,
        default=2048,
        help="Maximum selected target timesteps; <=0 disables the limit.",
    )

    selection.add_argument(
        "--target-sampling",
        choices=["first", "segments"],
        default="first",
        help=(
            "How --max-targets truncates the selection. 'first' keeps the first N "
            "timesteps (only the earliest attacks). 'segments' takes a contiguous "
            "block from the middle of every attack so all attacks are represented."
        ),
    )

    attack = parser.add_argument_group("attack configuration")
    attack.add_argument(
        "--hinge-margin",
        type=float,
        default=0.9,
        help=(
            "pgd_hinge: push each target's score below margin * theta (evasion) or "
            "above theta / margin (false alarm). Must be in (0, 1]."
        ),
    )
    attack.add_argument(
        "--attack",
        choices=ATTACK_CHOICES + ["all"],
        default="pgd_mse",
    )
    attack.add_argument(
        "--goal",
        choices=["evasion", "false_alarm", "both"],
        default="evasion",
    )
    attack.add_argument(
        "--scope",
        choices=["target", "history", "both"],
        default="both",
        help="Values that may be modified. Point models always use target.",
    )
    attack.add_argument(
        "--score",
        choices=["mean_mse", "max_mse", "threshold_max", "threshold_smooth"],
        default=None,
        help=(
            "Default: the detector's instance score (mean_mse; max_mse for the IPAL baselines). "
            
            "DIFFERENTIABLE OPTIMIZATION LOSS for fgsm_mse/pgd_mse/pgd_topk/corrshift. "
            "This is NOT the operative detector: attack success and detection rates are "
            "ALWAYS decided by the scalar instance-level theta+window detector "
            "(see --instance-threshold*). 'mean_mse' is the loss aligned with the "
            "repository detector (errors.mean(axis=1), as in main_train.py). "
            "'threshold_max'/'threshold_smooth' encode the legacy per-feature "
            "any_j(error_j>theta_j) rule and are kept ONLY as a research loss."
        ),
    )
    attack.add_argument(
        "--margin-beta",
        type=float,
        default=20.0,
        help="Smooth-max beta for threshold_smooth and margin-based attacks.",
    )

    budget = parser.add_argument_group("perturbation constraints")
    budget.add_argument(
        "--epsilon",
        type=float,
        default=0.10,
        help="L-infinity budget in standardized feature units.",
    )
    budget.add_argument(
        "--epsilon-raw-file",
        default=None,
        help=(
            "Optional .npy/.csv/.json vector of per-feature budgets in raw physical "
            "units. Converted through StandardScaler.scale_ and overrides --epsilon."
        ),
    )
    budget.add_argument(
        "--epsilon-range-fraction",
        type=float,
        default=None,
        help=(
            "Range-based per-feature budget: epsilon_j = fraction * (max_j - min_j) of the "
            "benign training data (in standardized units). Overrides --epsilon. "
            "Physical reading: each reading may move by this fraction of its normal range."
        ),
    )
    budget.add_argument(
        "--protect-actuators",
        action="store_true",
        help=(
            "Never modify actuator features (adversarial.targets.actuator_indices: SWaT P###, "
            "MV###, UV###; BATADAL STATUS_*; WADI *_STATUS; TEP '... (MV)'). Sensors stay modifiable."
        ),
    )
    budget.add_argument("--alpha", type=float, default=0.01, help="PGD step size.")
    budget.add_argument(
        "--alpha-relative",
        type=float,
        default=None,
        help=(
            "PGD step as a fraction of each feature's epsilon (e.g. 0.1 = epsilon/10). "
            "Overrides --alpha; use it with per-feature budgets (--epsilon-range-fraction)."
        ),
    )
    budget.add_argument("--iterations", type=int, default=20)
    budget.add_argument("--random-start", action="store_true")
    budget.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="pgd_topk: modified features per timestep and iteration.",
    )
    budget.add_argument(
        "--protected-cols",
        default="",
        help="Comma-separated feature names or zero-based feature indices.",
    )
    budget.add_argument(
        "--clip-train-range",
        action="store_true",
        help="Clip each feature to the standardized benign-training min/max.",
    )

    threshold = parser.add_argument_group("threshold and decision boundary")
    threshold.add_argument(
        "--thresholds",
        default=None,
        help=".npy/.csv/.json vector with one squared-error threshold per feature.",
    )
    threshold.add_argument(
        "--threshold-percentile",
        type=float,
        default=None,
        help=(
            "Estimate per-feature thresholds from benign training errors. Accepts "
            "0.995 or 99.5. Used ONLY as a differentiable loss for pgd_margin/pgd_cw; "
            "it is not the operative detector."
        ),
    )
    threshold.add_argument(
        "--reference-max-targets",
        type=int,
        default=10000,
        help="Maximum benign-training targets used for threshold/KL estimation.",
    )
    threshold.add_argument(
        "--detection-window",
        type=int,
        default=None,
        help=(
            "Consecutive-timestep window `w` of the scalar detector, exactly as each "
            "model's cached_detect(): a timestep is flagged only if `w` consecutive "
            "instance scores exceed theta. Applied on the WHOLE series then restricted "
            "to selected targets. Pass best_window from the model .json (tuned jointly with theta by main_train.py)."
        ),
    )
    threshold.add_argument(
        "--gru-window-rule",
        choices=["same", "legacy"],
        default="same",
        help=(
            "Window rule for GRU. same (default): the centered rule that detector/gru.py "
            "uses since commit f9dd48b, identical to the other models. legacy: the "
            "original repository's 'full' convolution with backfill; only for GRU models "
            "whose theta and window were tuned with it. Ignored for other models."
        ),
    )
    threshold.add_argument(
        "--instance-threshold",
        type=float,
        default=None,
        help=(
            "Scalar threshold theta on the aggregated per-instance score: best_theta from "
            "the model .json written by main_train.py on its validation split. This "
            "reproduces the ESORICS instance-level detector and is the PREFERRED way to "
            "set theta. Takes precedence over --instance-threshold-percentile; if both "
            "are given, the two values are compared and a divergence beyond "
            "--sanity-tolerance is reported."
        ),
    )
    threshold.add_argument(
        "--instance-threshold-percentile",
        type=float,
        default=None,
        help=(
            "Recompute theta internally as np.quantile(validation_instance_errors, p), "
            "reproducing main_train.py on its chronological validation split (AE: the last "
            "20%% of the training rows; sequence: utils.train_val_history_idx_split). "
            "Accepts 0.95 or 95. "
            "See --instance-threshold-ref to select the benign reference set."
        ),
    )
    threshold.add_argument(
        "--instance-threshold-ref",
        choices=["validation", "training"],
        default="validation",
        help=(
            "Benign reference set for --instance-threshold-percentile. 'validation' "
            "(default) reproduces main_train.py's chronological validation split exactly. "
            "'training' uses a uniform sample of the whole training set (legacy behaviour, "
            "runs slightly strict and does NOT match main_train.py)."
        ),
    )
    threshold.add_argument(
        "--instance-score",
        choices=["mean_mse", "max_mse"],
        default=None,
        help=(
            "Aggregation of per-feature squared errors into the per-instance score used "
            "for the detection decision AND for theta reproduction. Default: the detector's "
            "own (with --model-dir: mean_mse for the neural detectors of main_train.py, max_mse "
            "for the IPAL baselines; otherwise mean_mse)."
        ),
    )

    sanity = parser.add_argument_group("sanity check / reproducibility")
    sanity.add_argument(
        "--sanity-check",
        action="store_true",
        help=(
            "Reproduce main_train.py's scalar detector and print theta plus the benign/"
            "attack detection rate on the full test series, then EXIT without attacking. "
            "Run this first: if the numbers do not match main_train.py the benchmark is "
            "not trustworthy. Requires --instance-threshold-percentile (and/or "
            "--instance-threshold)."
        ),
    )
    sanity.add_argument(
        "--sanity-tolerance",
        type=float,
        default=0.05,
        help=(
            "Relative tolerance for the theta divergence check between "
            "--instance-threshold and the validation-reproduced theta."
        ),
    )

    cw = parser.add_argument_group("CW-style margin attack")
    cw.add_argument(
        "--cw-confidence",
        type=float,
        default=0.0,
        help="Required margin beyond the detector boundary.",
    )
    cw.add_argument(
        "--cw-l2-weight",
        type=float,
        default=0.0,
        help="Optional L2 regularization weight inside the projected CW-style loss.",
    )

    kl = parser.add_argument_group("experimental residual-KL attack")
    kl.add_argument(
        "--kl-reference",
        default="auto",
        help=(
            "'auto' estimates a benign residual profile from training data; otherwise "
            "provide a .npy/.csv/.json positive vector with one value per feature."
        ),
    )
    kl.add_argument("--kl-temperature", type=float, default=1.0)
    kl.add_argument(
        "--kl-score-weight",
        type=float,
        default=1.0,
        help="Weight of detector-score alignment added to the KL objective.",
    )

    corr = parser.add_argument_group("CorrShift black-box attack")
    corr.add_argument(
        "--corrshift-rounds",
        type=int,
        default=1,
        help="Greedy correlation-guided search rounds.",
    )
    corr.add_argument(
        "--corrshift-step",
        type=float,
        default=None,
        help="Standardized step per round; defaults to --alpha.",
    )
    corr.add_argument(
        "--corrshift-step-relative",
        type=float,
        default=None,
        help="Step per accepted move as a fraction of each feature's epsilon "
             "(overrides --corrshift-step).",
    )
    corr.add_argument(
        "--corrshift-eligible",
        action="store_true",
        help="Evasion: score only the clean-detected targets E and shift only the "
             "rows feeding them (same protocol as --eligible-protocol).",
    )
    corr.add_argument(
        "--corrshift-top-k",
        type=int,
        default=0,
        help="Keep only k strongest anchor correlations; 0 keeps all features.",
    )
    corr.add_argument(
        "--corrshift-min-abs-corr",
        type=float,
        default=0.0,
        help="Ignore correlations with smaller absolute value.",
    )
    corr.add_argument(
        "--corrshift-range-fraction",
        type=float,
        default=None,
        help=(
            "Optional original-style feature budget: fraction * benign standardized "
            "feature range. Overrides the regular epsilon only for CorrShift."
        ),
    )

    feva = parser.add_argument_group("CorrShift as in FEVA-ICS (--attack corrshift_feva)")
    feva.add_argument(
        "--feva-batch",
        type=int,
        default=60,
        help="Consecutive rows per batch; each batch gets its own constant shift "
             "(FEVA-ICS uses 60 on SWaT).",
    )
    feva.add_argument(
        "--feva-corr-source",
        choices=["attacked", "train"],
        default="attacked",
        help="Correlations from the rows being attacked (as in FEVA-ICS) or from "
             "benign training data.",
    )

    output = parser.add_argument_group("saved outputs")
    output.add_argument(
        "--save-series",
        choices=["full", "delta", "changed", "none"],
        default="full",
        help=(
            "full: complete adversarial series; delta: perturbation only; changed: only the "
            "modified rows (original + adversarial, scaled and raw) in changed_rows.npz, "
            "small enough for sweeps and for later explainability; none: nothing."
        ),
    )
    output.add_argument(
        "--save-raw-csv",
        action="store_true",
        help="Also save the complete adversarial series in physical units as CSV.",
    )

    protocol = parser.add_argument_group("PGD eligible-set evaluation")
    protocol.add_argument("--eligible-protocol", action="store_true",
                          help="evasion with one white-box attack: fixed clean E, iteration metrics, "
                               "dual checkpoints (adversarial/sequence_protocol.py).")
    protocol.add_argument("--restarts", type=int, default=1,
                          help="Independent initializations with seed + restart; E stays fixed.")
    protocol.add_argument("--return-point", choices=["best_loss", "best_asr"], default="best_asr",
                          help="Returned series in eligible protocol; both checkpoints are saved, as "
                               "best_*_changed_rows.npz (and the full best_*_scaled.npy with --save-series full).")
    args = parser.parse_args()
    if args.model_dir:
        from detector.store import apply_to_args, read
        apply_to_args(args, read(args.model_dir), parser)
    elif not args.model_type or not args.model_path:
        parser.error("give --model-dir, or --model-type and --model-path")
    if args.detection_window is None:
        args.detection_window = 1
    if args.instance_score is None:
        args.instance_score = "mean_mse"
    if args.score is None:  # optimise what the detector thresholds (max_mse for the IPAL baselines)
        args.score = args.instance_score
    if args.eligible_protocol:
        if args.goal != "evasion":
            parser.error("--eligible-protocol requires --goal evasion")
        if args.attack in ("corrshift", "corrshift_feva", "all"):
            parser.error("--eligible-protocol needs a single white-box attack "
                         "(not corrshift/corrshift_feva/all; corrshift_feva always uses E)")
        if args.instance_threshold is None and args.instance_threshold_percentile is None:
            parser.error("Eligible protocol requires an instance threshold or percentile")
    if args.restarts < 1:
        parser.error("--restarts must be >= 1")
    if args.epsilon_range_fraction is not None and args.epsilon_range_fraction <= 0:
        parser.error("--epsilon-range-fraction must be positive")
    if args.restarts > 1 and (not args.eligible_protocol or not args.random_start):
        parser.error("Multiple restarts require --eligible-protocol and --random-start")
    if args.start is not None and args.end is None:
        parser.error("--start requires --end")
    if args.end is not None and args.start is None:
        parser.error("--end requires --start")
    if args.model_type == "LIN" and args.target_offset != 0:
        parser.error("LIN is one-step (X[i-1] -> X[i]): use --history 1 --target-offset 0")
    if args.alpha_relative is not None and args.alpha_relative <= 0:
        parser.error("--alpha-relative must be positive")
    if args.model_type in SEQUENCE_MODELS and (args.history is None or args.history <= 0):
        parser.error("--history must be a positive integer for CNN/DNN/GRU/LSTM (1 for LIN)")
    if args.epsilon < 0 or args.alpha < 0:
        parser.error("--epsilon and --alpha must be non-negative")
    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    if args.margin_beta <= 0 or args.kl_temperature <= 0:
        parser.error("--margin-beta and --kl-temperature must be positive")
    if not 0.0 < args.hinge_margin <= 1.0:
        parser.error("--hinge-margin must be in (0, 1]")
    if args.attack == "pgd_hinge" and args.instance_threshold is None \
            and args.instance_threshold_percentile is None:
        parser.error("pgd_hinge requires --instance-threshold or --instance-threshold-percentile")
    if args.detection_window <= 0:
        parser.error("--detection-window must be positive")
    return args
