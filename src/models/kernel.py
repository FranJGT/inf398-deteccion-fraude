"""Kernel models: SVM RBF and Gaussian Process Classifier."""
from __future__ import annotations

import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from sklearn.svm import SVC

from src.config import SEED


def stratified_subsample(
    X,
    y,
    n_samples: int,
    seed: int = SEED,
    include_all_positive: bool = True,
):
    """Return a reproducible class-aware subset.

    By default every positive sample is kept and the remaining budget is filled
    with negative samples. This makes small kernel runs useful for rare-event
    evaluation while still testing on the full test set.
    """
    if n_samples <= 0:
        raise ValueError("n_samples debe ser > 0")

    y_arr = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_arr == 1)
    neg_idx = np.flatnonzero(y_arr == 0)

    if include_all_positive:
        chosen_pos = pos_idx
    else:
        n_pos = min(len(pos_idx), max(1, int(n_samples * y_arr.mean())))
        chosen_pos = rng.choice(pos_idx, size=n_pos, replace=False)

    neg_budget = max(0, n_samples - len(chosen_pos))
    neg_budget = min(neg_budget, len(neg_idx))
    chosen_neg = rng.choice(neg_idx, size=neg_budget, replace=False)
    chosen = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(chosen)

    if hasattr(X, "iloc"):
        X_sub = X.iloc[chosen]
    else:
        X_sub = X[chosen]
    if hasattr(y, "iloc"):
        y_sub = y.iloc[chosen]
    else:
        y_sub = y_arr[chosen]
    return X_sub, y_sub


def build_svm_rbf(
    C: float = 1.0,
    gamma: str | float = "scale",
    class_weight: str | dict | None = "balanced",
    probability: bool = False,
) -> SVC:
    """Build an RBF-kernel SVM for imbalanced binary classification."""
    return SVC(
        C=C,
        kernel="rbf",
        gamma=gamma,
        class_weight=class_weight,
        probability=probability,
        cache_size=500,
        random_state=SEED,
    )


def build_gaussian_process() -> GaussianProcessClassifier:
    """Build a compact Gaussian Process Classifier with an RBF kernel."""
    kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * RBF(
        length_scale=1.0,
        length_scale_bounds="fixed",
    )
    return GaussianProcessClassifier(
        kernel=kernel,
        optimizer=None,
        max_iter_predict=100,
        random_state=SEED,
        n_jobs=-1,
    )
