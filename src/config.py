"""Configuración global del proyecto."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEED = 42

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

TEST_SIZE = 0.2
N_SPLITS_CV = 5

NUMERIC_FEATURES_TO_SCALE = ["Time", "Amount"]
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
TARGET = "Class"

LOGREG_PARAMS = {
    "max_iter": 1000,
    "solver": "liblinear",
    "random_state": SEED,
}

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 12,
    "n_jobs": -1,
    "random_state": SEED,
}

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "random_state": SEED,
    "n_jobs": -1,
}

SVM_SUBSAMPLE_SIZE = 20_000
GP_SUBSAMPLE_SIZE = 2_000

SVM_PARAM_DISTRIBUTIONS = {
    "C": [0.5, 1.0, 2.0, 5.0],
    "gamma": ["scale", 0.001, 0.01, 0.1],
}

RF_TUNING_PARAM_DISTRIBUTIONS = {
    "n_estimators": [150, 250, 350],
    "max_depth": [8, 12, 16, None],
    "min_samples_leaf": [1, 2, 4],
}

XGB_TUNING_PARAM_DISTRIBUTIONS = {
    "n_estimators": [200, 300, 400],
    "max_depth": [3, 5, 6],
    "learning_rate": [0.03, 0.07, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
