"""Métricas de evaluación para clasificación binaria desbalanceada.

AUC-PR es la métrica principal: con clase positiva al 0.17 %, AUC-ROC infla
los resultados (cualquier modelo trivial puede alcanzar 0.95+). AUC-PR
penaliza adecuadamente los falsos positivos en este régimen.

Ref.: Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More
Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced
Datasets. PLoS ONE, 10(3): e0118432.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def eval_classifier(y_true, y_pred, y_proba) -> dict:
    """Calcula el set completo de métricas para un clasificador binario."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "auc_pr": average_precision_score(y_true, y_proba),
        "auc_roc": roc_auc_score(y_true, y_proba),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def precision_at_k(y_true, y_proba, k: int) -> float:
    """Precisión calculada sobre las k transacciones con mayor score.

    Modela un escenario operativo donde un analista humano revisa las top-k
    transacciones más sospechosas por día.
    """
    if k <= 0:
        raise ValueError("k debe ser > 0")
    order = np.argsort(y_proba)[::-1][:k]
    top_k_true = np.asarray(y_true)[order]
    return float(top_k_true.sum() / k)


def pr_curve_data(y_true, y_proba):
    """Retorna precision, recall y umbrales para graficar la curva PR."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    return precision, recall, thresholds


def roc_curve_data(y_true, y_proba):
    """Retorna fpr, tpr y umbrales para graficar la curva ROC."""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return fpr, tpr, thresholds


def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """Convierte un dict {nombre_modelo: dict_de_métricas} a un DataFrame ordenado."""
    df = pd.DataFrame(results).T
    cols = [
        "auc_pr",
        "auc_roc",
        "f1",
        "precision",
        "recall",
        "precision_at_100",
        "threshold",
        "brier",
        "log_loss",
        "tp",
        "fp",
        "fn",
        "tn",
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols].sort_values("auc_pr", ascending=False)


def find_best_threshold_by_f1(y_true, y_proba) -> tuple[float, float]:
    """Encuentra el umbral que maximiza F1.

    Retorna (umbral_óptimo, f1_máximo).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1_vals = 2 * precision * recall / (precision + recall + 1e-12)
    idx = int(np.argmax(f1_vals[:-1]))
    return float(thresholds[idx]), float(f1_vals[idx])


def minmax_scale_scores(y_score) -> np.ndarray:
    """Escala scores arbitrarios al rango [0, 1] preservando el ranking."""
    scores = np.asarray(y_score, dtype=float)
    lo = float(np.min(scores))
    hi = float(np.max(scores))
    if hi <= lo:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def probability_losses(y_true, y_proba) -> dict:
    """Calcula Brier y log loss para scores probabilisticos."""
    proba = np.asarray(y_proba, dtype=float)
    proba = np.clip(proba, 1e-7, 1 - 1e-7)
    return {
        "brier": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, proba, labels=[0, 1]),
    }


def eval_scores(
    y_true,
    y_score,
    threshold: float | None = None,
    y_proba_for_loss=None,
    k: int = 100,
) -> dict:
    """Evalua un score continuo con el umbral que maximiza F1 por defecto.

    `y_score` puede ser una probabilidad, una decision_function o un error de
    reconstruccion. AUC-PR y AUC-ROC dependen solo del ranking; F1, precision y
    recall se calculan con `threshold` o con el mejor umbral por F1.
    """
    score = np.asarray(y_score, dtype=float)
    if threshold is None:
        threshold, f1_max = find_best_threshold_by_f1(y_true, score)
    else:
        y_pred_tmp = (score >= threshold).astype(int)
        f1_max = f1_score(y_true, y_pred_tmp, zero_division=0)

    y_pred = (score >= threshold).astype(int)
    metrics = eval_classifier(y_true, y_pred, score)
    metrics["threshold"] = float(threshold)
    metrics["f1"] = float(f1_max)
    metrics["precision_at_100"] = precision_at_k(y_true, score, min(k, len(score)))

    if y_proba_for_loss is not None:
        metrics.update(probability_losses(y_true, y_proba_for_loss))

    return metrics
