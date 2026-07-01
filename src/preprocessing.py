"""Preprocesamiento: escalado robusto de Time y Amount.

V1–V28 ya están en escala PCA (centradas, varianza unitaria aproximada) y no
necesitan re-escalado. Time y Amount sí — Amount tiene cola larga y outliers,
por eso usamos RobustScaler (basado en mediana y rango intercuartil).
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler

from src.config import NUMERIC_FEATURES_TO_SCALE, PCA_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Construye el ColumnTransformer que escala solo Time y Amount."""
    return ColumnTransformer(
        transformers=[
            ("scaler", RobustScaler(), NUMERIC_FEATURES_TO_SCALE),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def fit_transform_train_test(X_train, X_test):
    """Ajusta el preprocesador en train y aplica a ambos splits."""
    preprocessor = build_preprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    return X_train_scaled, X_test_scaled, preprocessor


def get_feature_order():
    """Orden de columnas tras el ColumnTransformer (scaler primero, luego passthrough)."""
    return NUMERIC_FEATURES_TO_SCALE + PCA_FEATURES
