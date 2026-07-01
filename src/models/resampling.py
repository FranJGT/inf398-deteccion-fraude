"""Pipeline con SMOTE para sobremuestreo de la clase minoritaria.

CRÍTICO: SMOTE debe aplicarse DENTRO del fold de validación cruzada, nunca
antes del split. Si se aplica antes, las muestras sintéticas del fold de
validación derivan de las del fold de entrenamiento → leakage.

Se usa `imblearn.pipeline.Pipeline` que sabe aplicar pasos de resampling
solo en `fit`, no en `predict`.
"""
from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer

from src.config import SEED
from src.models.baseline import build_logreg


def build_smote_logreg_pipeline(preprocessor: ColumnTransformer) -> ImbPipeline:
    """Pipeline: scaler → SMOTE → LogisticRegression."""
    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=SEED)),
            ("classifier", build_logreg(class_weight=None)),
        ]
    )
