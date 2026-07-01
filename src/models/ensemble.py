"""Modelos de ensamblado: Random Forest y XGBoost."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.config import RF_PARAMS, XGB_PARAMS


def build_random_forest(class_weight: str | dict | None = "balanced") -> RandomForestClassifier:
    """Random Forest con class_weight='balanced' por defecto."""
    return RandomForestClassifier(class_weight=class_weight, **RF_PARAMS)


def build_xgboost(scale_pos_weight: float | None = None) -> XGBClassifier:
    """XGBoost con scale_pos_weight para manejar desbalance.

    scale_pos_weight ≈ n_negativos / n_positivos. Para el dataset:
    284315 / 492 ≈ 577.
    """
    params = dict(XGB_PARAMS)
    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight
    return XGBClassifier(**params)
