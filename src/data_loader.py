"""Carga, validación y división del dataset Credit Card Fraud Detection."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, PCA_FEATURES, SEED, TARGET, TEST_SIZE


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Carga el CSV de Kaggle. Lanza FileNotFoundError si no existe."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encuentra el dataset en {path}. "
            "Ejecuta `kaggle datasets download -d mlg-ulb/creditcardfraud -p data/ --unzip`."
        )
    return pd.read_csv(path)


def validate_dataset(df: pd.DataFrame) -> None:
    """Valida que el DataFrame coincida con el dataset esperado."""
    assert df.shape == (284_807, 31), f"Forma inesperada: {df.shape}"
    expected_cols = ["Time", *PCA_FEATURES, "Amount", TARGET]
    assert list(df.columns) == expected_cols, "Columnas no coinciden con el esperado"
    assert df.isna().sum().sum() == 0, "El dataset contiene NaN"
    ratio = df[TARGET].mean()
    assert 0.0015 < ratio < 0.002, f"Ratio de fraude fuera de rango: {ratio}"


def get_train_test_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    seed: int = SEED,
):
    """Split estratificado por la variable objetivo.

    Retorna X_train, X_test, y_train, y_test.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )


def get_temporal_train_test_split(
    df: pd.DataFrame,
    train_fraction: float = 0.7,
):
    """Split temporal: primeras transacciones para train y ultimas para test.

    Retorna X_train, X_test, y_train, y_test sin mezclar pasado y futuro.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction debe estar entre 0 y 1")
    df_sorted = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    split_idx = int(len(df_sorted) * train_fraction)
    train = df_sorted.iloc[:split_idx]
    test = df_sorted.iloc[split_idx:]
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]
    return X_train, X_test, y_train, y_test
