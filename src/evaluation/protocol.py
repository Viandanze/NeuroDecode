"""Strict within-subject cross-validation protocol.

Ported from NeuroDecode_MVP (方案三) so both repos report numbers the same way.

Rules:
1. Fixed epoch budget. No inner validation split, no early stopping and no
   checkpoint selection on the test fold. (The old ``benchmark_lr.train_dl``
   kept the epoch with the best *test-fold* accuracy -> test-set leak, and the
   numbers were optimistic.)
2. Sliding-window augmentation on the training fold only: every trial is cut
   into fixed-length windows (``win``, ``stride``), the windows inherit the
   trial label. At test time every window of a trial is scored separately and
   the probabilities are averaged back to one prediction per trial.
3. Fold-wise standardization for classical models: mean/std come from the
   training fold only.
4. Multi-seed repeats of the whole stratified CV; report mean +/- std over
   seeds plus Cohen's kappa and the summed confusion matrix.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

DEFAULT_SEEDS = (42, 7, 2024)
DEFAULT_WIN = 320      # 2 s at 160 Hz
DEFAULT_STRIDE = 20    # 0.125 s -> 5 windows per 401-sample epoch
# Fixed epoch budget / learning rate for the deep models. The ND EEGNet has no
# batch norm and needs more updates than the MVP one: a training-fold-only probe
# (S002, 5 folds) shows train accuracy 0.99 at 20 epochs and 1.00 at 30 epochs
# with lr 2e-3, and the training loss flat from there. Chosen on the training
# fold only; the test fold is never used to pick an epoch.
DEFAULT_EPOCHS = 30
DEFAULT_LR = 2e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_BATCH_SIZE = 16


def sliding_windows(
    X: np.ndarray,
    win: int = DEFAULT_WIN,
    stride: int = DEFAULT_STRIDE,
):
    """Cut each trial into fixed-length windows.

    Args:
        X: (n_trials, n_channels, n_times)
        win: window length in samples (clipped to ``n_times``)
        stride: step in samples

    Returns:
        (stacked, K): ``stacked`` has shape (K * n_trials, n_channels, win) where
        block k holds window k of every trial, so labels align with
        ``np.tile(y, K)``.
    """
    n_times = X.shape[-1]
    win = min(win, n_times)
    starts = list(range(0, n_times - win + 1, stride)) or [0]
    chunks = [X[:, :, s:s + win] for s in starts]
    return np.concatenate(chunks, axis=0), len(starts)


def standardize_fold(X_tr: np.ndarray, X_te: np.ndarray):
    """Z-score using statistics of the training fold only."""
    mean = X_tr.mean()
    std = X_tr.std()
    return (X_tr - mean) / (std + 1e-8), (X_te - mean) / (std + 1e-8)


def score_predictions(y_true, y_pred) -> Dict[str, object]:
    """Accuracy, Cohen's kappa and confusion matrix for one fold."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def fit_fixed_epochs(
    model,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 42,
    device: str = "cpu",
):
    """Train ``model`` for a fixed number of epochs and return the last weights.

    ``X_tr`` is (n, channels, time); the batch/channel dim is added here so all
    ND deep models (EEGNet / ShallowConvNet / EEGConformer) accept the tensor.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)

    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_tr)).float().unsqueeze(1),
        torch.from_numpy(y_tr).long(),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = torch.nn.CrossEntropyLoss()
    model.to(device)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict_proba_windows(
    model,
    X: np.ndarray,
    win: int = DEFAULT_WIN,
    stride: int = DEFAULT_STRIDE,
    device: str = "cpu",
) -> np.ndarray:
    """Score every window of every trial, then average the probabilities per trial."""
    import torch

    Xw, K = sliding_windows(X, win, stride)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(Xw)).float().unsqueeze(1).to(device)
        prob = torch.softmax(model(x), dim=1).cpu().numpy()
    return prob.reshape(K, -1, prob.shape[-1]).mean(axis=0)


def repeated_cv(
    X: np.ndarray,
    y: np.ndarray,
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_folds: int = 5,
    standardize: bool = True,
) -> Dict[str, object]:
    """Run the outer multi-seed CV loop.

    Args:
        fit_predict: ``(X_tr, y_tr, X_te, seed) -> predicted labels for X_te``.
        standardize: apply fold-wise z-score before handing data to fit_predict.
    """
    seeds = list(seeds)
    per_seed_acc, per_seed_kappa, cms = [], [], []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_acc, fold_kappa = [], []
        for tr, te in skf.split(X, y):
            if standardize:
                X_tr, X_te = standardize_fold(X[tr], X[te])
            else:
                X_tr, X_te = X[tr], X[te]
            pred = fit_predict(X_tr, y[tr], X_te, seed)
            s = score_predictions(y[te], pred)
            fold_acc.append(s["accuracy"])
            fold_kappa.append(s["kappa"])
            cms.append(np.asarray(s["confusion_matrix"]))
        per_seed_acc.append(float(np.mean(fold_acc)))
        per_seed_kappa.append(float(np.mean(fold_kappa)))

    return {
        "n_folds": n_folds,
        "seeds": seeds,
        "accuracy_mean": float(np.mean(per_seed_acc)),
        "accuracy_std": float(np.std(per_seed_acc)),
        "kappa_mean": float(np.mean(per_seed_kappa)),
        "kappa_std": float(np.std(per_seed_kappa)),
        "per_seed_accuracy": per_seed_acc,
        "per_seed_kappa": per_seed_kappa,
        "confusion_matrix_sum": np.sum(cms, axis=0).tolist(),
    }
