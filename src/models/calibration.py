"""Probability calibration helpers."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV


def build_calibrated_classifier(
    estimator,
    method: str = "sigmoid",
    cv: int = 3,
    n_jobs: int | None = None,
) -> CalibratedClassifierCV:
    """Wrap an estimator with Platt/sigmoid or isotonic calibration."""
    if method not in {"sigmoid", "isotonic"}:
        raise ValueError("method debe ser 'sigmoid' o 'isotonic'")
    return CalibratedClassifierCV(
        estimator=estimator,
        method=method,
        cv=cv,
        n_jobs=n_jobs,
    )
