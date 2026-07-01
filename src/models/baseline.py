"""Modelos baseline: regresión logística vanilla y balanceada."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression

from src.config import LOGREG_PARAMS


def build_logreg(class_weight: str | None = None) -> LogisticRegression:
    """Construye una LogisticRegression.

    class_weight='balanced' aplica peso inverso a la frecuencia de cada clase.
    """
    return LogisticRegression(class_weight=class_weight, **LOGREG_PARAMS)
