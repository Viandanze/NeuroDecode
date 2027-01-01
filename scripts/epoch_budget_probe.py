# -*- coding: utf-8 -*-
"""Training-fold-only convergence probe for the epoch budget.

Why: the strict benchmark uses a fixed epoch budget and never looks at the test
fold, so the budget itself has to be justified from the training data alone.
This script trains the deep decoder on the *training folds only* and records the
training-set accuracy at several checkpoints. Nothing here touches a test fold,
so the curve can be used to pick an epoch budget without leaking test labels.

Usage:
    python scripts/epoch_budget_probe.py --subjects 1 2 3 --models eegnet \
        --max_epochs 90 --checkpoints 15 30 45 60 75 90 \
        --out outputs/epoch_budget_probe.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sklearn.model_selection import StratifiedKFold  # noqa: E402

from src.evaluation.protocol import (  # noqa: E402
    DEFAULT_LR,
    DEFAULT_WEIGHT_DECAY,
    DEFAULT_BATCH_SIZE,
    DEFAULT_WIN,
    DEFAULT_STRIDE,
    sliding_windows,
    standardize_fold,
)

import benchmark_lr as bench  # noqa: E402


def train_one_fold(model, X_tr, y_tr, max_epochs, lr, wd, batch_size, seed, checkpoints):
    """Train and return {checkpoint: train accuracy} for one fold."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_tr)).float().unsqueeze(1),
        torch.from_numpy(y_tr).long(),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    crit = torch.nn.CrossEntropyLoss()

    curve = {}
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                x = torch.from_numpy(np.ascontiguousarray(X_tr)).float().unsqueeze(1)
                pred = model(x).argmax(dim=1).numpy()
            curve[epoch] = float((pred == y_tr).mean())
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=str(ROOT / "data"))
    ap.add_argument("--paradigm", default="lr412")
    ap.add_argument("--subjects", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--models", nargs="+", default=["eegnet"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max_epochs", type=int, default=90)
    ap.add_argument("--checkpoints", nargs="+", type=int, default=[15, 30, 45, 60, 75, 90])
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    ap.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/epoch_budget_probe.json")
    args = ap.parse_args()

    checkpoints = set(args.checkpoints)
    out = {"checkpoints": args.checkpoints, "seed": args.seed,
           "protocol": "training folds only, no test evaluation",
           "per_subject": {}, "per_model_mean": {}}

    for model_name in args.models:
        per_subject = {}
        for subject in args.subjects:
            X, y = bench.load_subject_epochs(args.data_path, subject, args.paradigm)
            skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
            fold_curves = []
            for tr, _te in skf.split(X, y):
                X_tr, _ = standardize_fold(X[tr], X[tr])  # stats from training fold only
                X_fit, K = sliding_windows(X_tr, DEFAULT_WIN, DEFAULT_STRIDE)
                y_fit = np.tile(y[tr], K)
                model = bench.build_deep_model(model_name, X_fit.shape[1], X_fit.shape[-1],
                                               int(len(np.unique(y))))
                curve = train_one_fold(model, X_fit, y_fit, args.max_epochs, args.lr,
                                       args.weight_decay, args.batch_size, args.seed,
                                       checkpoints)
                fold_curves.append(curve)
            per_subject[f"S{subject:03d}"] = {
                str(ep): float(np.mean([c[ep] for c in fold_curves])) for ep in args.checkpoints
            }
            print(f"{model_name} S{subject:03d}: "
                  + "  ".join(f"{ep}->{per_subject[f'S{subject:03d}'][str(ep)]:.3f}"
                              for ep in args.checkpoints), flush=True)
        out["per_subject"][model_name] = per_subject
        out["per_model_mean"][model_name] = {
            str(ep): float(np.mean([per_subject[s][str(ep)] for s in per_subject]))
            for ep in args.checkpoints
        }
        print(f"{model_name} mean train acc: "
              + "  ".join(f"{ep}->{out['per_model_mean'][model_name][str(ep)]:.3f}"
                          for ep in args.checkpoints), flush=True)

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", path)


if __name__ == "__main__":
    main()
