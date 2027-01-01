#!/usr/bin/env python3
"""
Standard Left/Right Hand MI Benchmark (within-subject, 5-fold CV)

Fixes data-recipe issues of the old 39% 4-class run:
  - runs = [4, 8, 12]  (pure imagined left/right fist, consistent T1/T2 semantics,
                        45 trials per subject, MNE-official decoding recipe)
  - bandpass 8-30 Hz   (mu 8-12 + beta 18-26 sensorimotor rhythms)
  - CAR reference      (common average reference)
  - epoch window 0.5-3.0 s after cue (core MI interval, 401 samples @160 Hz)
  - per-channel z-score normalization per epoch

Evaluation protocol (strict, see src/evaluation/protocol.py):
  - fixed epoch budget, no inner validation split, no early stopping, and no
    checkpoint selection on the test fold (the old code kept the epoch with the
    best test-fold accuracy, which leaked the test set into model selection)
  - sliding-window augmentation on the training fold only (win=320 / stride=20,
    5 windows per epoch); at test time window probabilities are averaged per trial
  - fold-wise standardization (mean/std from the training fold only)
  - multi-seed repeats of the whole CV; report mean +/- std over seeds + Cohen's kappa

Models: EEGNet, ShallowConvNet, EEGConformer, TCN (deep) vs CSP, Riemann MDM (classic
baselines); `ensemble` = soft voting over CSP, Riemann MDM, EEGNet, ShallowConvNet.

Usage:
    python scripts/benchmark_lr.py --quick --subjects 1          # link check
    python scripts/benchmark_lr.py --subjects 1 2 3 4 5 6 7 8 --paradigm lr412 \\
        --models csp riemann eegnet shallow --seeds 42 7 2024
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import mne
from mne import Epochs
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf
from mne.channels import make_standard_montage

import torch

from src.evaluation.protocol import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_SEEDS,
    DEFAULT_STRIDE,
    DEFAULT_WIN,
    fit_fixed_epochs,
    predict_proba_windows,
    repeated_cv,
    sliding_windows,
)
from src.models.eegnet import EEGNetClassifier
from src.models.csp import CSPClassifier
from src.models.riemann_mdm import RiemannMDMClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("benchmark_lr")

RUNS = [4, 8, 12]  # imagined opening/closing left or right fist (full recipe)

# Members of the "ensemble" row: the decoders that are above chance on their own
# (two classical baselines + two deep decoders).  Each member is trained exactly as in
# its own row and their per-trial probabilities are averaged (soft voting).
ENSEMBLE_MEMBERS = ("csp", "riemann", "eegnet", "shallow")

PARADIGMS = {
    # run 4 only: imagined left/right fist, 30 trials, uses local cache
    "lr4": {"runs": [4], "classes": {"left": "T1", "right": "T2"}},
    # runs 4/8/12: imagined left/right fist, 45 trials (MNE official recipe)
    "lr412": {"runs": [4, 8, 12], "classes": {"left": "T1", "right": "T2"}},
    # runs 4+5: 4-class MI (left/right fist, both fists, both feet), 60 trials
    "mi45": {"runs": [4, 5], "classes": {"left": "T1", "right": "T2",
                                          "fists": "T5", "feet": "T6"}},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default="./data/")
    p.add_argument("--paradigm", default="lr4", choices=list(PARADIGMS))
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                   help="fixed epoch budget (no early stopping)")
    p.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS),
                   help="repeats of the whole CV (fold split + init)")
    p.add_argument("--aug_win", type=int, default=DEFAULT_WIN,
                   help="sliding-window length for train-fold augmentation (samples)")
    p.add_argument("--aug_stride", type=int, default=DEFAULT_STRIDE,
                   help="sliding-window stride (samples)")
    p.add_argument("--no_augment", action="store_true",
                   help="disable sliding-window augmentation (test-time averaging too)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--outdir", default="./outputs/")
    p.add_argument("--out_name", default=None,
                   help="fixed run directory name under --outdir; enables per-subject resume")
    p.add_argument("--quick", action="store_true", help="fast link check: 2 folds, 2 epochs, 1 seed")
    p.add_argument("--models", nargs="+",
                   default=["csp", "riemann", "eegnet", "shallow", "conformer"])
    return p.parse_args()


def _prep_raw(raw):
    eegbci.standardize(raw)
    raw.set_montage(make_standard_montage("standard_1005"), on_missing="ignore")
    raw.filter(8.0, 30.0, fir_design="firwin", verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw


def _epoch_raw(raw, class_map):
    """class_map: annotation name -> 1-based label, e.g. {'T1': 1, 'T2': 2}"""
    events, event_map = mne.events_from_annotations(raw, verbose=False)
    name_to_id = {v: k for k, v in event_map.items()}
    keep = [[ev[0], 0, class_map[name_to_id[ev[2]]]]
            for ev in events if name_to_id[ev[2]] in class_map]
    if not keep:
        raise ValueError(f"no events matching {class_map}, have {event_map}")
    events = np.array(keep, dtype=int)
    event_id = {name: i + 1 for i, name in enumerate(class_map)}
    epochs = Epochs(raw, events, event_id=event_id,
                    tmin=0.5, tmax=3.0, baseline=None, preload=True, verbose=False)
    X = epochs.get_data().astype(np.float32)
    y = (epochs.events[:, -1] - 1).astype(np.int64)
    mu = X.mean(axis=2, keepdims=True)
    sd = X.std(axis=2, keepdims=True) + 1e-8
    return (X - mu) / sd, y


def load_subject_epochs(data_path: str, subject: int, paradigm: str):
    """Load paradigm runs, apply 8-30 Hz bandpass + CAR, epoch 0.5-3.0 s."""
    spec = PARADIGMS[paradigm]
    runs = spec["runs"]
    fnames = eegbci.load_data(subject, runs, path=data_path, update_path=True, verbose=False)

    if paradigm in ("lr4", "lr412"):
        # T1/T2 semantics identical across runs -> concat then epoch
        raw = concatenate_raws([_prep_raw(read_raw_edf(f, preload=True, verbose=False))
                                for f in fnames])
        X, y = _epoch_raw(raw, {"T1": 1, "T2": 2})
    else:
        # mi45: T1/T2 mean different things per run -> epoch per run, then stack
        Xs, ys, base = [], [], 0
        run_class_maps = [{4: {"T1": 1, "T2": 2}, 5: {"T1": 3, "T2": 4}}[r] for r in runs]
        for f, cmap in zip(fnames, run_class_maps):
            raw = _prep_raw(read_raw_edf(f, preload=True, verbose=False))
            Xi, yi = _epoch_raw(raw, cmap)
            Xs.append(Xi)
            ys.append(yi + base)
            base += len(cmap)
        X, y = np.concatenate(Xs), np.concatenate(ys)
    return X, y


def build_deep_model(name: str, n_channels: int, n_times: int, n_classes: int):
    """Construct one of the ND deep decoders for input (B, 1, n_channels, n_times)."""
    if name == "eegnet":
        # Canonical EEGNet (Lawhern et al., 2018) normalises after every conv
        # block. Without BatchNorm the ~2.7k-parameter net cannot absorb the
        # per-subject scale differences and loses ~6 points in this protocol.
        return EEGNetClassifier(n_channels=n_channels, n_times=n_times,
                                n_classes=n_classes, use_batchnorm=True,
                                apply_softmax=False)
    if name == "shallow":
        from src.models.advanced import ShallowConvNet
        return ShallowConvNet(n_channels=n_channels, n_times=n_times, n_classes=n_classes)
    if name == "conformer":
        from src.models.advanced import EEGConformer
        return EEGConformer(n_channels=n_channels, n_times=n_times, n_classes=n_classes)
    if name == "tcn":
        from src.models.advanced import TCN
        return TCN(n_channels=n_channels, n_times=n_times, n_classes=n_classes)
    raise ValueError(f"unknown model {name}")


def _deep_probs(name, X_tr, y_tr, X_te, args, device, win, stride, seed, n_classes):
    """Train one deep decoder on the training fold, return per-trial probabilities.

    Train-fold sliding windows, test-time window averaging (strict protocol).
    """
    if win < X_tr.shape[-1]:
        X_fit, K = sliding_windows(X_tr, win, stride)
        y_fit = np.tile(y_tr, K)
        n_times = win
    else:
        X_fit, y_fit, n_times = X_tr, y_tr, X_tr.shape[-1]

    model = build_deep_model(name, X_tr.shape[1], n_times, n_classes)
    model = fit_fixed_epochs(model, X_fit, y_fit, epochs=args.epochs, lr=args.lr,
                             weight_decay=args.weight_decay,
                             batch_size=args.batch_size, seed=seed, device=device)
    return predict_proba_windows(model, X_te, win=n_times, stride=stride, device=device)


def _member_probs(name, X_tr, y_tr, X_te, args, device, win, stride, seed, n_classes):
    """Per-trial class probabilities of one ensemble member on the test fold."""
    if name == "csp":
        clf = CSPClassifier()
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)
    if name == "riemann":
        clf = RiemannMDMClassifier()
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)
    return _deep_probs(name, X_tr, y_tr, X_te, args, device, win, stride,
                       seed, n_classes)


def make_fit_predict(name, X, y, args, device, win, stride):
    """Build the (X_tr, y_tr, X_te, seed) -> pred closure for one model."""
    n_classes = int(len(np.unique(y)))

    def fit_predict(X_tr, y_tr, X_te, seed):
        if name == "csp":
            clf = CSPClassifier()
            clf.fit(X_tr, y_tr)
            return clf.predict(X_te)
        if name == "riemann":
            clf = RiemannMDMClassifier()
            clf.fit(X_tr, y_tr)
            return clf.predict(X_te)
        if name == "ensemble":
            # soft voting: average the per-trial probabilities of every member
            probs = [_member_probs(m, X_tr, y_tr, X_te, args, device, win, stride,
                                   seed, n_classes)
                     for m in ENSEMBLE_MEMBERS]
            return np.mean(probs, axis=0).argmax(axis=1)

        # deep models: train-fold sliding windows, test-time window averaging
        prob = _deep_probs(name, X_tr, y_tr, X_te, args, device, win, stride,
                           seed, n_classes)
        return prob.argmax(axis=1)

    return fit_predict


def _config_payload(args):
    return {"paradigm": args.paradigm,
            "runs": PARADIGMS[args.paradigm]["runs"],
            "bandpass": [8, 30], "tmin": 0.5, "tmax": 3.0,
            "sfreq": 160, "car": True, "folds": args.folds,
            "epochs": args.epochs, "lr": args.lr,
            "batch_size": args.batch_size, "seeds": args.seeds,
            "augment": None if args.no_augment else
            {"win": args.aug_win, "stride": args.aug_stride},
            "standardize": "fold-wise",
            "model_selection": "none (fixed epoch budget, no early stopping)",
            # Deep-model hyper-parameters that were fixed before the run
            # (canonical EEGNet: BatchNorm after every conv block).
            "eegnet": {"F1": 8, "D": 2, "kernel_length": 64,
                       "dropout_rate": 0.5, "pool_size": 4,
                       "use_batchnorm": True},
            "ensemble": {"members": list(ENSEMBLE_MEMBERS),
                         "rule": "mean of per-trial softmax probabilities"}}


def _summarize(results, models):
    """Grand mean over subjects (std = spread across subjects)."""
    summary = {}
    for name in models:
        if not results.get(name):
            continue
        means = [v["accuracy_mean"] for v in results[name].values()]
        kappas = [v["kappa_mean"] for v in results[name].values()]
        summary[name] = {"grand_mean": float(np.mean(means)),
                         "grand_std": float(np.std(means)),
                         "grand_kappa": float(np.mean(kappas)),
                         "n_subjects": len(means)}
    return summary


def _write_outputs(outdir, args, results, summary, complete):
    payload = {"config": _config_payload(args), "complete": complete,
               "per_subject": results, "summary": summary}
    with open(outdir / "benchmark.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    lines = ["# Left/Right Hand MI Benchmark (strict within-subject CV, runs 4/8/12, "
             "8-30 Hz, CAR, 0.5-3.0 s)", "",
             f"folds={args.folds}, epochs={args.epochs}, lr={args.lr}, seeds={args.seeds}, "
             f"augment={'off' if args.no_augment else f'win={args.aug_win}/stride={args.aug_stride}'}",
             f"complete={complete}",
             "", "| Model | Grand Mean Acc | Std | Kappa | Subjects |",
             "|---|---|---|---|---|"]
    for name in args.models:
        if name in summary:
            s = summary[name]
            lines.append(f"| {name} | {s['grand_mean']*100:.1f}% | {s['grand_std']*100:.1f}% | "
                         f"{s['grand_kappa']:.3f} | {s['n_subjects']} |")
    lines += ["", "## Per-subject mean accuracy", "",
              "| Subject | " + " | ".join(args.models) + " |",
              "|---" * (len(args.models) + 1) + "|"]
    subjects = sorted({k for m in args.models for k in results.get(m, {})})
    for subj_key in subjects:
        row = [f"{m}: {results[m][subj_key]['accuracy_mean']*100:.1f}%"
               if subj_key in results.get(m, {}) else "-"
               for m in args.models]
        lines.append(f"| {subj_key} | " + " | ".join(row) + " |")
    (outdir / "benchmark.md").write_text("\n".join(lines), encoding="utf-8")


def run_benchmark(args):
    if args.quick:
        args.folds, args.epochs = 2, 2
        args.seeds = args.seeds[:1]
        args.subjects = args.subjects[:1]

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"device={device}, folds={args.folds}, epochs={args.epochs}, "
             f"seeds={args.seeds}, models={args.models}, "
             f"aug={'off' if args.no_augment else f'win={args.aug_win}/stride={args.aug_stride}'}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(args.outdir) / (args.out_name or f"benchmark_lr_{ts}")
    outdir.mkdir(parents=True, exist_ok=True)

    results = {m: {} for m in args.models}
    done_file = outdir / "benchmark.json"
    if args.out_name and done_file.exists():
        prev = json.loads(done_file.read_text(encoding="utf-8"))
        for m in args.models:
            results[m] = prev.get("per_subject", {}).get(m, {})
        log.info(f"resume from {done_file}: "
                 f"{ {m: len(results[m]) for m in args.models} }")

    for subj in args.subjects:
        key = f"S{subj:03d}"
        if all(key in results[m] for m in args.models):
            log.info(f"{key} already done, skip")
            continue
        try:
            X, y = load_subject_epochs(args.data_path, subj, args.paradigm)
        except Exception as e:
            log.warning(f"{key} load failed: {e}")
            continue
        log.info(f"{key}: {X.shape}, class balance={np.bincount(y).tolist()}")

        for name in args.models:
            if key in results[name]:
                continue
            win = X.shape[-1] if args.no_augment else args.aug_win
            fit_predict = make_fit_predict(name, X, y, args, device, win, args.aug_stride)
            res = repeated_cv(X, y, fit_predict, seeds=args.seeds, n_folds=args.folds)
            res["epochs"] = args.epochs
            results[name][key] = res
            log.info(f"{key} {name:>9s}: acc={res['accuracy_mean']:.3f} "
                     f"+/-{res['accuracy_std']:.3f} kappa={res['kappa_mean']:.3f}")
            # write the results after every model, so an interrupted run keeps what finished
            _write_outputs(outdir, args, results, _summarize(results, args.models), complete=False)

    summary = _summarize(results, args.models)
    _write_outputs(outdir, args, results, summary, complete=True)

    log.info("=" * 60)
    for name, s in summary.items():
        log.info(f"{name:>10s}: {s['grand_mean']*100:.1f}% +/- {s['grand_std']*100:.1f}% "
                 f"kappa={s['grand_kappa']:.3f}")
    log.info(f"results -> {outdir}")
    return {"config": _config_payload(args), "per_subject": results, "summary": summary}


if __name__ == "__main__":
    run_benchmark(parse_args())
