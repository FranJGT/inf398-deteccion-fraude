"""Generador de los 10 notebooks experimentales.

Uso: `python _make_notebooks.py` desde la raíz del proyecto.
Produce notebooks/01..10_*.ipynb listos para ejecutar con nbconvert.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).parent / "notebooks"
NB_DIR.mkdir(exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


def save(name: str, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    }
    out = NB_DIR / name
    with open(out, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"  ✓ {out}")


# ---------------------------------------------------------------------------
# Notebook 01 — EDA
# ---------------------------------------------------------------------------
nb01 = [
    md("# 01 — Análisis Exploratorio del Dataset\n\n"
       "Dataset: *Credit Card Fraud Detection* (Kaggle, ULB). "
       "284 807 transacciones, 0.17 % fraude. Variables V1–V28 son componentes "
       "PCA de las features originales; Time y Amount son los valores crudos."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import seaborn as sns\n\n"
        "from src.config import FIGURES_DIR, TABLES_DIR\n"
        "from src.data_loader import load_data, validate_dataset\n\n"
        "FIGURES_DIR.mkdir(parents=True, exist_ok=True)\n"
        "TABLES_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "sns.set_theme(style='whitegrid', context='paper')\n"
        "plt.rcParams['figure.dpi'] = 110"
    ),
    code(
        "df = load_data()\n"
        "validate_dataset(df)\n"
        "print('Forma:', df.shape)\n"
        "print('Ratio de fraude:', df.Class.mean())\n"
        "print('Número de fraudes:', df.Class.sum())\n"
        "df.head(3)"
    ),
    md("## Estadísticas descriptivas"),
    code("df.describe().T"),
    md("## Figura 1 — Distribución de clases (escala logarítmica)"),
    code(
        "fig, ax = plt.subplots(figsize=(5, 3.2))\n"
        "counts = df['Class'].value_counts().sort_index()\n"
        "bars = ax.bar(['Legítima (0)', 'Fraude (1)'], counts.values,\n"
        "              color=['#4C72B0', '#C44E52'])\n"
        "ax.set_yscale('log')\n"
        "ax.set_ylabel('Número de transacciones (log)')\n"
        "ax.set_title('Distribución de clases — desbalance extremo (0.17 % fraude)')\n"
        "for b, v in zip(bars, counts.values):\n"
        "    ax.text(b.get_x()+b.get_width()/2, v*1.15, f'{v:,}',\n"
        "            ha='center', fontsize=9)\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'class_distribution.pdf', bbox_inches='tight')\n"
        "plt.show()"
    ),
    md("## Figura 2 — Distribución del monto (Amount) por clase"),
    code(
        "fig, ax = plt.subplots(figsize=(6, 3.2))\n"
        "ax.hist(df.loc[df.Class==0, 'Amount'], bins=60, alpha=0.6,\n"
        "        label='Legítima', color='#4C72B0', density=True)\n"
        "ax.hist(df.loc[df.Class==1, 'Amount'], bins=60, alpha=0.7,\n"
        "        label='Fraude', color='#C44E52', density=True)\n"
        "ax.set_xlim(0, 500)\n"
        "ax.set_xlabel('Monto (€)')\n"
        "ax.set_ylabel('Densidad')\n"
        "ax.set_title('Distribución de Amount por clase (recortado a 0–500 €)')\n"
        "ax.legend()\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'amount_distribution.pdf', bbox_inches='tight')\n"
        "plt.show()\n\n"
        "print('Estadísticas de Amount:')\n"
        "print(df.groupby('Class')['Amount'].describe().T)"
    ),
    md("## Figura 3 — Distribución temporal (Time)"),
    code(
        "fig, ax = plt.subplots(figsize=(6, 3.2))\n"
        "ax.hist(df.loc[df.Class==0, 'Time']/3600, bins=48, alpha=0.5,\n"
        "        label='Legítima', color='#4C72B0', density=True)\n"
        "ax.hist(df.loc[df.Class==1, 'Time']/3600, bins=48, alpha=0.7,\n"
        "        label='Fraude', color='#C44E52', density=True)\n"
        "ax.set_xlabel('Tiempo transcurrido (horas desde la primera transacción)')\n"
        "ax.set_ylabel('Densidad')\n"
        "ax.set_title('Distribución temporal — dos días, ciclos diurnos visibles')\n"
        "ax.legend()\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'time_distribution.pdf', bbox_inches='tight')\n"
        "plt.show()"
    ),
    md("## Figura 4 — Correlación de V1–V28 con la clase"),
    code(
        "corr = df.corr()['Class'].drop('Class').sort_values()\n"
        "fig, ax = plt.subplots(figsize=(6, 5))\n"
        "colors = ['#C44E52' if v < 0 else '#4C72B0' for v in corr.values]\n"
        "ax.barh(corr.index, corr.values, color=colors)\n"
        "ax.set_xlabel('Correlación de Pearson con Class')\n"
        "ax.set_title('Correlación de cada feature con la clase objetivo')\n"
        "ax.axvline(0, color='black', linewidth=0.5)\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'correlation_with_class.pdf', bbox_inches='tight')\n"
        "plt.show()\n\n"
        "print('Top features más correlacionadas (en valor absoluto):')\n"
        "print(corr.abs().sort_values(ascending=False).head(10))"
    ),
    md("## Conclusiones del EDA\n\n"
       "- Desbalance extremo: 0.17 % de fraudes (492 de 284 807). Cualquier "
       "modelo que prediga siempre clase 0 obtiene 99.83 % de accuracy, lo que "
       "hace que accuracy sea una métrica engañosa.\n"
       "- Amount tiene cola larga y outliers → justifica `RobustScaler`.\n"
       "- Time presenta ciclos diurnos en transacciones legítimas; los fraudes "
       "se distribuyen de forma más uniforme.\n"
       "- Las variables V1–V28 son ortogonales por construcción (PCA), por lo "
       "que no se requiere reducción adicional.\n"
       "- Features con mayor correlación con Class: V17, V14, V12, V10 "
       "(negativas) y V11, V4 (positivas)."),
]
save("01_eda.ipynb", nb01)

# ---------------------------------------------------------------------------
# Notebook 02 — LogReg baseline
# ---------------------------------------------------------------------------
nb02 = [
    md("# 02 — Baseline: Regresión Logística\n\n"
       "Entrenamos dos variantes de regresión logística (vanilla y con "
       "`class_weight='balanced'`) sobre el split estratificado 80/20. "
       "Evaluamos con AUC-PR (métrica principal), AUC-ROC, F1, recall y "
       "precision."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import pandas as pd\n\n"
        "from src.config import N_SPLITS_CV, SEED, TABLES_DIR\n"
        "from src.data_loader import get_train_test_split, load_data\n"
        "from src.metrics import compare_models, eval_classifier\n"
        "from src.models.baseline import build_logreg\n"
        "from src.preprocessing import fit_transform_train_test\n\n"
        "from sklearn.model_selection import StratifiedKFold, cross_val_score\n\n"
        "TABLES_DIR.mkdir(parents=True, exist_ok=True)"
    ),
    code(
        "df = load_data()\n"
        "X_train, X_test, y_train, y_test = get_train_test_split(df)\n"
        "X_train_s, X_test_s, preprocessor = fit_transform_train_test(X_train, X_test)\n"
        "print('Train:', X_train_s.shape, ' Test:', X_test_s.shape)\n"
        "print('Fraudes en train:', int(y_train.sum()), ' Fraudes en test:', int(y_test.sum()))"
    ),
    md("## LogReg vanilla (sin balanceo)"),
    code(
        "logreg = build_logreg(class_weight=None)\n"
        "logreg.fit(X_train_s, y_train)\n"
        "y_proba = logreg.predict_proba(X_test_s)[:, 1]\n"
        "y_pred = logreg.predict(X_test_s)\n"
        "m_vanilla = eval_classifier(y_test, y_pred, y_proba)\n"
        "print('LogReg vanilla:', m_vanilla)"
    ),
    md("## LogReg con `class_weight='balanced'`"),
    code(
        "logreg_bal = build_logreg(class_weight='balanced')\n"
        "logreg_bal.fit(X_train_s, y_train)\n"
        "y_proba_b = logreg_bal.predict_proba(X_test_s)[:, 1]\n"
        "y_pred_b = logreg_bal.predict(X_test_s)\n"
        "m_balanced = eval_classifier(y_test, y_pred_b, y_proba_b)\n"
        "print('LogReg balanced:', m_balanced)"
    ),
    md("## Validación cruzada estratificada (5-fold) — AUC-PR"),
    code(
        "skf = StratifiedKFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=SEED)\n"
        "cv_vanilla = cross_val_score(build_logreg(None), X_train_s, y_train,\n"
        "                              scoring='average_precision', cv=skf, n_jobs=-1)\n"
        "cv_balanced = cross_val_score(build_logreg('balanced'), X_train_s, y_train,\n"
        "                               scoring='average_precision', cv=skf, n_jobs=-1)\n"
        "print(f'LogReg vanilla  — AUC-PR CV: {cv_vanilla.mean():.4f} ± {cv_vanilla.std():.4f}')\n"
        "print(f'LogReg balanced — AUC-PR CV: {cv_balanced.mean():.4f} ± {cv_balanced.std():.4f}')"
    ),
    md("## Guardar resultados"),
    code(
        "results = {\n"
        "    'LogReg (vanilla)': m_vanilla,\n"
        "    'LogReg (class_weight=balanced)': m_balanced,\n"
        "}\n"
        "df_results = compare_models(results)\n"
        "df_results.to_csv(TABLES_DIR/'results_baseline.csv')\n"
        "df_results"
    ),
]
save("02_preprocessing_baseline.ipynb", nb02)

# ---------------------------------------------------------------------------
# Notebook 03 — Ensemble models
# ---------------------------------------------------------------------------
nb03 = [
    md("# 03 — Modelos de Ensamblado: Random Forest y XGBoost\n\n"
       "Los métodos de ensamblado son la familia más usada en la literatura "
       "de detección de fraude. Aquí entrenamos Random Forest (con "
       "`class_weight='balanced'`) y XGBoost (con `scale_pos_weight`)."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "from src.config import FIGURES_DIR, TABLES_DIR\n"
        "from src.data_loader import get_train_test_split, load_data\n"
        "from src.metrics import compare_models, eval_classifier\n"
        "from src.models.ensemble import build_random_forest, build_xgboost\n"
        "from src.preprocessing import fit_transform_train_test"
    ),
    code(
        "df = load_data()\n"
        "X_train, X_test, y_train, y_test = get_train_test_split(df)\n"
        "X_train_s, X_test_s, _ = fit_transform_train_test(X_train, X_test)\n"
        "n_pos = int(y_train.sum())\n"
        "n_neg = len(y_train) - n_pos\n"
        "scale_pos_weight = n_neg / n_pos\n"
        "print(f'scale_pos_weight para XGBoost = {scale_pos_weight:.1f}')"
    ),
    md("## Random Forest"),
    code(
        "rf = build_random_forest(class_weight='balanced')\n"
        "rf.fit(X_train_s, y_train)\n"
        "rf_proba = rf.predict_proba(X_test_s)[:, 1]\n"
        "rf_pred = rf.predict(X_test_s)\n"
        "m_rf = eval_classifier(y_test, rf_pred, rf_proba)\n"
        "print('Random Forest:', m_rf)"
    ),
    md("## XGBoost"),
    code(
        "xgb = build_xgboost(scale_pos_weight=scale_pos_weight)\n"
        "xgb.fit(X_train_s, y_train)\n"
        "xgb_proba = xgb.predict_proba(X_test_s)[:, 1]\n"
        "xgb_pred = xgb.predict(X_test_s)\n"
        "m_xgb = eval_classifier(y_test, xgb_pred, xgb_proba)\n"
        "print('XGBoost:', m_xgb)"
    ),
    md("## Importancia de variables"),
    code(
        "feat_names = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]\n"
        "imp = pd.Series(xgb.feature_importances_, index=feat_names).sort_values(ascending=False)\n\n"
        "fig, ax = plt.subplots(figsize=(5.5, 4))\n"
        "imp.head(15).iloc[::-1].plot.barh(ax=ax, color='#55A868')\n"
        "ax.set_xlabel('Importancia (XGBoost gain)')\n"
        "ax.set_title('Top-15 features más informativas (XGBoost)')\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'feature_importance.pdf', bbox_inches='tight')\n"
        "plt.show()\n\n"
        "imp.head(10)"
    ),
    md("## Guardar resultados"),
    code(
        "results = {\n"
        "    'Random Forest': m_rf,\n"
        "    'XGBoost': m_xgb,\n"
        "}\n"
        "df_results = compare_models(results)\n"
        "df_results.to_csv(TABLES_DIR/'results_ensemble.csv')\n"
        "df_results"
    ),
    code(
        "import joblib\n"
        "from src.config import MODELS_DIR\n"
        "MODELS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "joblib.dump(rf, MODELS_DIR/'random_forest.pkl')\n"
        "joblib.dump(xgb, MODELS_DIR/'xgboost.pkl')\n"
        "print('Modelos guardados en', MODELS_DIR)"
    ),
]
save("03_ensemble_models.ipynb", nb03)

# ---------------------------------------------------------------------------
# Notebook 04 — SMOTE
# ---------------------------------------------------------------------------
nb04 = [
    md("# 04 — Comparación SMOTE vs class_weight\n\n"
       "SMOTE (Synthetic Minority Over-sampling Technique, Chawla et al. 2002) "
       "genera muestras sintéticas de la clase minoritaria interpolando entre "
       "vecinos. Aquí lo comparamos contra `class_weight='balanced'` usando "
       "regresión logística como clasificador base.\n\n"
       "**Importante:** SMOTE se aplica DENTRO del fold de CV (vía "
       "`imblearn.pipeline.Pipeline`) para evitar leakage de muestras "
       "sintéticas del fold de validación."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "from sklearn.model_selection import StratifiedKFold, cross_val_score\n\n"
        "from src.config import N_SPLITS_CV, SEED, TABLES_DIR\n"
        "from src.data_loader import get_train_test_split, load_data\n"
        "from src.metrics import compare_models, eval_classifier\n"
        "from src.models.baseline import build_logreg\n"
        "from src.models.resampling import build_smote_logreg_pipeline\n"
        "from src.preprocessing import build_preprocessor, fit_transform_train_test"
    ),
    code(
        "df = load_data()\n"
        "X_train, X_test, y_train, y_test = get_train_test_split(df)\n"
        "X_train_s, X_test_s, _ = fit_transform_train_test(X_train, X_test)"
    ),
    md("## LogReg + SMOTE (pipeline)"),
    code(
        "smote_pipe = build_smote_logreg_pipeline(build_preprocessor())\n"
        "smote_pipe.fit(X_train, y_train)  # usa preprocessor interno\n"
        "smote_proba = smote_pipe.predict_proba(X_test)[:, 1]\n"
        "smote_pred = smote_pipe.predict(X_test)\n"
        "m_smote = eval_classifier(y_test, smote_pred, smote_proba)\n"
        "print('LogReg + SMOTE:', m_smote)"
    ),
    md("## Validación cruzada — SMOTE dentro del fold (sin leakage)"),
    code(
        "skf = StratifiedKFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=SEED)\n"
        "smote_pipe_cv = build_smote_logreg_pipeline(build_preprocessor())\n"
        "cv_smote = cross_val_score(smote_pipe_cv, X_train, y_train,\n"
        "                            scoring='average_precision', cv=skf, n_jobs=-1)\n"
        "print(f'LogReg + SMOTE — AUC-PR CV: {cv_smote.mean():.4f} ± {cv_smote.std():.4f}')"
    ),
    md("## Guardar resultados"),
    code(
        "results = {'LogReg + SMOTE': m_smote}\n"
        "df_results = compare_models(results)\n"
        "df_results.to_csv(TABLES_DIR/'results_smote.csv')\n"
        "df_results"
    ),
]
save("04_smote_comparison.ipynb", nb04)

# ---------------------------------------------------------------------------
# Notebook 05 — Results summary
# ---------------------------------------------------------------------------
nb05 = [
    md("# 05 — Consolidación de resultados y figuras finales\n\n"
       "Carga los CSVs individuales generados por los notebooks 02–04, "
       "produce la tabla comparativa final, las curvas PR/ROC superpuestas "
       "y la matriz de confusión del mejor modelo."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import joblib\n\n"
        "from sklearn.metrics import precision_recall_curve, roc_curve\n\n"
        "from src.config import FIGURES_DIR, MODELS_DIR, TABLES_DIR\n"
        "from src.data_loader import get_train_test_split, load_data\n"
        "from src.metrics import find_best_threshold_by_f1, precision_at_k\n"
        "from src.models.baseline import build_logreg\n"
        "from src.models.ensemble import build_random_forest, build_xgboost\n"
        "from src.models.resampling import build_smote_logreg_pipeline\n"
        "from src.preprocessing import build_preprocessor, fit_transform_train_test"
    ),
    code(
        "# Consolidar tablas\n"
        "files = ['results_baseline.csv', 'results_ensemble.csv', 'results_smote.csv']\n"
        "df_all = pd.concat([pd.read_csv(TABLES_DIR/f, index_col=0) for f in files])\n"
        "df_all = df_all.sort_values('auc_pr', ascending=False)\n"
        "df_all.to_csv(TABLES_DIR/'results_summary.csv')\n"
        "df_all"
    ),
    md("## Re-entrenar para curvas (cargar modelos serializados cuando sea posible)"),
    code(
        "df = load_data()\n"
        "X_train, X_test, y_train, y_test = get_train_test_split(df)\n"
        "X_train_s, X_test_s, _ = fit_transform_train_test(X_train, X_test)\n\n"
        "n_pos = int(y_train.sum())\n"
        "scale_pos_weight = (len(y_train) - n_pos) / n_pos\n\n"
        "models = {}\n"
        "models['LogReg (vanilla)'] = build_logreg(None).fit(X_train_s, y_train)\n"
        "models['LogReg (balanced)'] = build_logreg('balanced').fit(X_train_s, y_train)\n"
        "models['LogReg + SMOTE'] = build_smote_logreg_pipeline(build_preprocessor()).fit(X_train, y_train)\n"
        "try:\n"
        "    models['Random Forest'] = joblib.load(MODELS_DIR/'random_forest.pkl')\n"
        "    models['XGBoost'] = joblib.load(MODELS_DIR/'xgboost.pkl')\n"
        "except FileNotFoundError:\n"
        "    models['Random Forest'] = build_random_forest('balanced').fit(X_train_s, y_train)\n"
        "    models['XGBoost'] = build_xgboost(scale_pos_weight=scale_pos_weight).fit(X_train_s, y_train)\n\n"
        "# Generar probabilidades para cada modelo\n"
        "probas = {}\n"
        "for name, m in models.items():\n"
        "    Xt = X_test if 'SMOTE' in name else X_test_s\n"
        "    probas[name] = m.predict_proba(Xt)[:, 1]\n"
        "print('Modelos preparados:', list(probas.keys()))"
    ),
    md("## Figura 5 — Curvas Precision-Recall comparadas"),
    code(
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']\n"
        "from sklearn.metrics import average_precision_score\n"
        "for (name, p), c in zip(probas.items(), colors):\n"
        "    prec, rec, _ = precision_recall_curve(y_test, p)\n"
        "    ap = average_precision_score(y_test, p)\n"
        "    ax.plot(rec, prec, color=c, lw=1.5, label=f'{name} (AP={ap:.3f})')\n"
        "ax.set_xlabel('Recall')\n"
        "ax.set_ylabel('Precision')\n"
        "ax.set_title('Curvas Precision-Recall — conjunto de prueba')\n"
        "ax.legend(loc='lower left', fontsize=8)\n"
        "ax.grid(True, alpha=0.3)\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'pr_curves_comparison.pdf', bbox_inches='tight')\n"
        "plt.show()"
    ),
    md("## Figura 6 — Curvas ROC comparadas"),
    code(
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "from sklearn.metrics import roc_auc_score\n"
        "for (name, p), c in zip(probas.items(), colors):\n"
        "    fpr, tpr, _ = roc_curve(y_test, p)\n"
        "    auc = roc_auc_score(y_test, p)\n"
        "    ax.plot(fpr, tpr, color=c, lw=1.5, label=f'{name} (AUC={auc:.3f})')\n"
        "ax.plot([0,1],[0,1], '--', color='gray', alpha=0.5)\n"
        "ax.set_xlabel('False Positive Rate')\n"
        "ax.set_ylabel('True Positive Rate')\n"
        "ax.set_title('Curvas ROC — conjunto de prueba')\n"
        "ax.legend(loc='lower right', fontsize=8)\n"
        "ax.grid(True, alpha=0.3)\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'roc_curves_comparison.pdf', bbox_inches='tight')\n"
        "plt.show()"
    ),
    md("## Figura 7 — Matriz de confusión del mejor modelo (umbral por F1 máximo)"),
    code(
        "best_name = max(probas, key=lambda n: average_precision_score(y_test, probas[n]))\n"
        "best_proba = probas[best_name]\n"
        "thr, f1_max = find_best_threshold_by_f1(y_test, best_proba)\n"
        "best_pred = (best_proba >= thr).astype(int)\n"
        "from sklearn.metrics import confusion_matrix\n"
        "cm = confusion_matrix(y_test, best_pred)\n\n"
        "fig, ax = plt.subplots(figsize=(4.5, 3.8))\n"
        "im = ax.imshow(cm, cmap='Blues')\n"
        "ax.set_xticks([0,1]); ax.set_yticks([0,1])\n"
        "ax.set_xticklabels(['Legítima', 'Fraude'])\n"
        "ax.set_yticklabels(['Legítima', 'Fraude'])\n"
        "ax.set_xlabel('Predicción'); ax.set_ylabel('Real')\n"
        "ax.set_title(f'Matriz de confusión — {best_name}\\n(umbral={thr:.3f}, F1={f1_max:.3f})')\n"
        "for i in range(2):\n"
        "    for j in range(2):\n"
        "        v = cm[i,j]; color = 'white' if v > cm.max()/2 else 'black'\n"
        "        ax.text(j, i, f'{v:,}', ha='center', va='center', color=color, fontsize=11)\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'confusion_matrix_best.pdf', bbox_inches='tight')\n"
        "plt.show()\n"
        "print(f'Mejor modelo: {best_name}')\n"
        "print(f'precision@100 = {precision_at_k(y_test, best_proba, 100):.3f}')"
    ),
    md("## Exportar tabla en formato LaTeX"),
    code(
        "df_tex = df_all[['auc_pr', 'auc_roc', 'f1', 'precision', 'recall']].copy()\n"
        "df_tex.index.name = 'Modelo'\n"
        "df_tex.columns = ['AUC-PR', 'AUC-ROC', 'F1', 'Precision', 'Recall']\n"
        "df_tex = df_tex.round(4)\n"
        "tex = df_tex.to_latex(float_format='%.4f', escape=True,\n"
        "                      caption='Comparación de modelos en el conjunto de prueba.',\n"
        "                      label='tab:results')\n"
        "with open(TABLES_DIR/'results_summary.tex', 'w') as f:\n"
        "    f.write(tex)\n"
        "print(tex)"
    ),
]
save("05_results_summary.ipynb", nb05)

# ---------------------------------------------------------------------------
# Notebook 06 — Kernel models
# ---------------------------------------------------------------------------
nb06 = [
    md("# 06 — Modelos con Kernel: SVM RBF y Gaussian Process\n\n"
       "Se completan dos familias previstas en la definición del proyecto. "
       "Por el costo de los kernels, ambos modelos se entrenan en subsamples "
       "estratificados que conservan todos los fraudes de entrenamiento y "
       "rellenan con negativos aleatorios. La evaluación se realiza siempre "
       "sobre el test completo."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import joblib\n\n"
        "from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold\n\n"
        "from src.config import GP_SUBSAMPLE_SIZE, MODELS_DIR, SEED, SVM_SUBSAMPLE_SIZE, SVM_PARAM_DISTRIBUTIONS, TABLES_DIR\n"
        "from src.data_loader import get_train_test_split, load_data\n"
        "from src.metrics import compare_models, eval_scores\n"
        "from src.models.kernel import build_gaussian_process, build_svm_rbf, stratified_subsample\n"
        "from src.preprocessing import fit_transform_train_test\n\n"
        "TABLES_DIR.mkdir(parents=True, exist_ok=True)\n"
        "MODELS_DIR.mkdir(parents=True, exist_ok=True)"
    ),
    code(
        "df = load_data()\n"
        "X_train, X_test, y_train, y_test = get_train_test_split(df)\n"
        "X_train_s, X_test_s, _ = fit_transform_train_test(X_train, X_test)\n"
        "print('Train/Test:', X_train_s.shape, X_test_s.shape)\n"
        "print('Fraudes train/test:', int(y_train.sum()), int(y_test.sum()))"
    ),
    md("## SVM RBF con tuning acotado"),
    code(
        "# Objetivo declarado: 20k. En la ejecucion local se aplica el fallback\n"
        "# pragmatico a 10k para mantener tiempo/memoria razonables.\n"
        "svm_n = min(SVM_SUBSAMPLE_SIZE, 10_000, len(X_train_s))\n"
        "X_svm, y_svm = stratified_subsample(X_train_s, y_train, svm_n, seed=SEED)\n"
        "print('Subsample SVM:', X_svm.shape, 'fraudes:', int(np.asarray(y_svm).sum()))\n\n"
        "svm_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)\n"
        "svm_search = RandomizedSearchCV(\n"
        "    estimator=build_svm_rbf(),\n"
        "    param_distributions=SVM_PARAM_DISTRIBUTIONS,\n"
        "    n_iter=4,\n"
        "    scoring='average_precision',\n"
        "    cv=svm_cv,\n"
        "    n_jobs=-1,\n"
        "    random_state=SEED,\n"
        "    verbose=1,\n"
        ")\n"
        "svm_search.fit(X_svm, y_svm)\n"
        "svm_score = svm_search.decision_function(X_test_s)\n"
        "m_svm = eval_scores(y_test, svm_score)\n"
        "print('Mejores parametros SVM:', svm_search.best_params_)\n"
        "print('SVM RBF:', m_svm)\n"
        "joblib.dump(svm_search.best_estimator_, MODELS_DIR/'svm_rbf.pkl')"
    ),
    md("## Gaussian Process Classifier"),
    code(
        "# Objetivo inicial: 5k. Fallback aplicado: 2k por costo O(n^3).\n"
        "gp_n = min(GP_SUBSAMPLE_SIZE, len(X_train_s))\n"
        "X_gp, y_gp = stratified_subsample(X_train_s, y_train, gp_n, seed=SEED)\n"
        "print('Subsample GP:', X_gp.shape, 'fraudes:', int(np.asarray(y_gp).sum()))\n\n"
        "gp = build_gaussian_process()\n"
        "gp.fit(X_gp, y_gp)\n"
        "gp_proba = gp.predict_proba(X_test_s)[:, 1]\n"
        "m_gp = eval_scores(y_test, gp_proba, y_proba_for_loss=gp_proba)\n"
        "print('Gaussian Process:', m_gp)\n"
        "joblib.dump(gp, MODELS_DIR/'gaussian_process.pkl')"
    ),
    md("## Guardar resultados y scores"),
    code(
        "results = {\n"
        "    'SVM RBF (subsample 10k)': m_svm,\n"
        "    'Gaussian Process (subsample 2k)': m_gp,\n"
        "}\n"
        "df_results = compare_models(results)\n"
        "df_results.to_csv(TABLES_DIR/'results_kernel.csv')\n\n"
        "scores = pd.DataFrame({\n"
        "    'y_true': np.asarray(y_test),\n"
        "    'SVM RBF': svm_score,\n"
        "    'Gaussian Process': gp_proba,\n"
        "})\n"
        "scores.to_csv(TABLES_DIR/'scores_kernel.csv', index=False)\n"
        "df_results"
    ),
]
save("06_kernel_models.ipynb", nb06)

# ---------------------------------------------------------------------------
# Notebook 07 — Autoencoder anomaly detector
# ---------------------------------------------------------------------------
nb07 = [
    md("# 07 — Autoencoder como Detector de Anomalías\n\n"
       "El autoencoder se entrena solo con transacciones legítimas. En test, "
       "un error de reconstrucción alto se interpreta como mayor sospecha de "
       "fraude."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import torch\n\n"
        "from src.config import FIGURES_DIR, MODELS_DIR, TABLES_DIR\n"
        "from src.data_loader import get_train_test_split, load_data\n"
        "from src.metrics import compare_models, eval_scores\n"
        "from src.models.autoencoder import reconstruction_errors, train_autoencoder\n"
        "from src.preprocessing import fit_transform_train_test\n\n"
        "FIGURES_DIR.mkdir(parents=True, exist_ok=True)\n"
        "TABLES_DIR.mkdir(parents=True, exist_ok=True)\n"
        "MODELS_DIR.mkdir(parents=True, exist_ok=True)"
    ),
    code(
        "df = load_data()\n"
        "X_train, X_test, y_train, y_test = get_train_test_split(df)\n"
        "X_train_s, X_test_s, _ = fit_transform_train_test(X_train, X_test)\n"
        "print('Train/Test:', X_train_s.shape, X_test_s.shape)"
    ),
    md("## Entrenamiento"),
    code(
        "ae, history = train_autoencoder(\n"
        "    X_train_s,\n"
        "    y_train,\n"
        "    input_dim=X_train_s.shape[1],\n"
        "    epochs=30,\n"
        "    batch_size=2048,\n"
        "    lr=1e-3,\n"
        "    patience=5,\n"
        ")\n"
        "history_df = pd.DataFrame(history)\n"
        "history_df.to_csv(TABLES_DIR/'autoencoder_history.csv', index=False)\n"
        "history_df.tail()"
    ),
    md("## Evaluación por error de reconstrucción"),
    code(
        "train_err = reconstruction_errors(ae, X_train_s)\n"
        "test_err = reconstruction_errors(ae, X_test_s)\n"
        "m_ae = eval_scores(y_test, test_err)\n"
        "print('Autoencoder:', m_ae)\n"
        "torch.save(ae.state_dict(), MODELS_DIR/'autoencoder.pt')"
    ),
    md("## Figura — Distribución del error de reconstrucción"),
    code(
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "legit = test_err[np.asarray(y_test) == 0]\n"
        "fraud = test_err[np.asarray(y_test) == 1]\n"
        "ax.hist(legit, bins=80, alpha=0.65, density=True, label='Legítima', color='#4C72B0')\n"
        "ax.hist(fraud, bins=40, alpha=0.75, density=True, label='Fraude', color='#C44E52')\n"
        "ax.set_xscale('log')\n"
        "ax.set_xlabel('Error de reconstrucción (MSE, escala log)')\n"
        "ax.set_ylabel('Densidad')\n"
        "ax.set_title('Autoencoder — distribución del error en test')\n"
        "ax.legend()\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'autoencoder_reconstruction_error.pdf', bbox_inches='tight')\n"
        "plt.show()"
    ),
    md("## Guardar resultados y scores"),
    code(
        "results = {'Autoencoder anomaly score': m_ae}\n"
        "df_results = compare_models(results)\n"
        "df_results.to_csv(TABLES_DIR/'results_autoencoder.csv')\n\n"
        "scores = pd.DataFrame({\n"
        "    'y_true': np.asarray(y_test),\n"
        "    'Autoencoder': test_err,\n"
        "})\n"
        "scores.to_csv(TABLES_DIR/'scores_autoencoder.csv', index=False)\n"
        "df_results"
    ),
]
save("07_autoencoder_anomaly.ipynb", nb07)

# ---------------------------------------------------------------------------
# Notebook 08 — Tuning and calibration
# ---------------------------------------------------------------------------
nb08 = [
    md("# 08 — Tuning Acotado y Calibración de Probabilidades\n\n"
       "Se realiza una búsqueda aleatoria pequeña para Random Forest y XGBoost "
       "optimizando AUC-PR, y luego se comparan calibraciones sigmoid/Platt e "
       "isotónica."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import joblib\n\n"
        "from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold\n\n"
        "from src.config import RF_TUNING_PARAM_DISTRIBUTIONS, SEED, TABLES_DIR, MODELS_DIR, XGB_TUNING_PARAM_DISTRIBUTIONS\n"
        "from src.data_loader import get_train_test_split, load_data\n"
        "from src.metrics import compare_models, eval_scores\n"
        "from src.models.calibration import build_calibrated_classifier\n"
        "from src.models.ensemble import build_random_forest, build_xgboost\n"
        "from src.preprocessing import fit_transform_train_test\n\n"
        "TABLES_DIR.mkdir(parents=True, exist_ok=True)\n"
        "MODELS_DIR.mkdir(parents=True, exist_ok=True)"
    ),
    code(
        "df = load_data()\n"
        "X_train, X_test, y_train, y_test = get_train_test_split(df)\n"
        "X_train_s, X_test_s, _ = fit_transform_train_test(X_train, X_test)\n"
        "n_pos = int(y_train.sum())\n"
        "scale_pos_weight = (len(y_train) - n_pos) / n_pos\n"
        "cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)\n"
        "print('scale_pos_weight:', round(scale_pos_weight, 2))"
    ),
    md("## RandomizedSearchCV — Random Forest"),
    code(
        "rf_search = RandomizedSearchCV(\n"
        "    estimator=build_random_forest(class_weight='balanced'),\n"
        "    param_distributions=RF_TUNING_PARAM_DISTRIBUTIONS,\n"
        "    n_iter=4,\n"
        "    scoring='average_precision',\n"
        "    cv=cv,\n"
        "    n_jobs=-1,\n"
        "    random_state=SEED,\n"
        "    verbose=1,\n"
        ")\n"
        "rf_search.fit(X_train_s, y_train)\n"
        "rf_tuned = rf_search.best_estimator_\n"
        "rf_proba = rf_tuned.predict_proba(X_test_s)[:, 1]\n"
        "m_rf_tuned = eval_scores(y_test, rf_proba, y_proba_for_loss=rf_proba)\n"
        "print('RF best:', rf_search.best_params_)\n"
        "print('RF tuned:', m_rf_tuned)\n"
        "joblib.dump(rf_tuned, MODELS_DIR/'random_forest_tuned.pkl')"
    ),
    md("## RandomizedSearchCV — XGBoost"),
    code(
        "xgb_search = RandomizedSearchCV(\n"
        "    estimator=build_xgboost(scale_pos_weight=scale_pos_weight),\n"
        "    param_distributions=XGB_TUNING_PARAM_DISTRIBUTIONS,\n"
        "    n_iter=4,\n"
        "    scoring='average_precision',\n"
        "    cv=cv,\n"
        "    n_jobs=1,\n"
        "    random_state=SEED,\n"
        "    verbose=1,\n"
        ")\n"
        "xgb_search.fit(X_train_s, y_train)\n"
        "xgb_tuned = xgb_search.best_estimator_\n"
        "xgb_proba = xgb_tuned.predict_proba(X_test_s)[:, 1]\n"
        "m_xgb_tuned = eval_scores(y_test, xgb_proba, y_proba_for_loss=xgb_proba)\n"
        "print('XGB best:', xgb_search.best_params_)\n"
        "print('XGB tuned:', m_xgb_tuned)\n"
        "joblib.dump(xgb_tuned, MODELS_DIR/'xgboost_tuned.pkl')"
    ),
    md("## Calibración Platt/sigmoid e isotónica"),
    code(
        "calibration_results = {}\n"
        "calibration_scores = {'y_true': np.asarray(y_test)}\n"
        "for base_name, estimator in [('RF tuned', rf_tuned), ('XGB tuned', xgb_tuned)]:\n"
        "    for method in ['sigmoid', 'isotonic']:\n"
        "        name = f'{base_name} + calib {method}'\n"
        "        calibrated = build_calibrated_classifier(estimator, method=method, cv=3, n_jobs=1)\n"
        "        calibrated.fit(X_train_s, y_train)\n"
        "        proba = calibrated.predict_proba(X_test_s)[:, 1]\n"
        "        calibration_results[name] = eval_scores(y_test, proba, y_proba_for_loss=proba)\n"
        "        calibration_scores[name] = proba\n"
        "        joblib.dump(calibrated, MODELS_DIR/(name.lower().replace(' ', '_').replace('+', 'plus') + '.pkl'))\n"
        "        print(name, calibration_results[name])"
    ),
    md("## Guardar resultados y scores"),
    code(
        "tuned_results = {\n"
        "    'Random Forest tuned': m_rf_tuned,\n"
        "    'XGBoost tuned': m_xgb_tuned,\n"
        "}\n"
        "compare_models(tuned_results).to_csv(TABLES_DIR/'results_tuned.csv')\n"
        "compare_models(calibration_results).to_csv(TABLES_DIR/'results_calibration.csv')\n\n"
        "scores = pd.DataFrame({\n"
        "    'y_true': np.asarray(y_test),\n"
        "    'Random Forest tuned': rf_proba,\n"
        "    'XGBoost tuned': xgb_proba,\n"
        "    **{k: v for k, v in calibration_scores.items() if k != 'y_true'},\n"
        "})\n"
        "scores.to_csv(TABLES_DIR/'scores_tuned_calibration.csv', index=False)\n"
        "compare_models({**tuned_results, **calibration_results})"
    ),
]
save("08_tuning_calibration.ipynb", nb08)

# ---------------------------------------------------------------------------
# Notebook 09 — Temporal split
# ---------------------------------------------------------------------------
nb09 = [
    md("# 09 — Experimento con Split Temporal\n\n"
       "El split estratificado mezcla pasado y futuro. Este notebook evalúa un "
       "escenario más cercano a despliegue: entrenar con el primer 70% temporal "
       "y probar con el 30% restante."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "from src.config import TABLES_DIR\n"
        "from src.data_loader import get_temporal_train_test_split, load_data\n"
        "from src.metrics import compare_models, eval_scores\n"
        "from src.models.baseline import build_logreg\n"
        "from src.models.ensemble import build_random_forest, build_xgboost\n"
        "from src.preprocessing import fit_transform_train_test\n\n"
        "TABLES_DIR.mkdir(parents=True, exist_ok=True)"
    ),
    code(
        "df = load_data()\n"
        "X_train, X_test, y_train, y_test = get_temporal_train_test_split(df, train_fraction=0.7)\n"
        "X_train_s, X_test_s, _ = fit_transform_train_test(X_train, X_test)\n"
        "n_pos = int(y_train.sum())\n"
        "scale_pos_weight = (len(y_train) - n_pos) / max(n_pos, 1)\n"
        "print('Temporal train/test:', X_train_s.shape, X_test_s.shape)\n"
        "print('Fraudes train/test:', int(y_train.sum()), int(y_test.sum()))"
    ),
    code(
        "models = {\n"
        "    'Temporal LogReg vanilla': build_logreg(None),\n"
        "    'Temporal Random Forest': build_random_forest('balanced'),\n"
        "    'Temporal XGBoost': build_xgboost(scale_pos_weight=scale_pos_weight),\n"
        "}\n"
        "results = {}\n"
        "scores = {'y_true': np.asarray(y_test)}\n"
        "for name, model in models.items():\n"
        "    model.fit(X_train_s, y_train)\n"
        "    proba = model.predict_proba(X_test_s)[:, 1]\n"
        "    results[name] = eval_scores(y_test, proba, y_proba_for_loss=proba)\n"
        "    scores[name] = proba\n"
        "    print(name, results[name])"
    ),
    code(
        "df_results = compare_models(results)\n"
        "df_results.to_csv(TABLES_DIR/'results_temporal.csv')\n"
        "pd.DataFrame(scores).to_csv(TABLES_DIR/'scores_temporal.csv', index=False)\n"
        "df_results"
    ),
]
save("09_temporal_split.ipynb", nb09)

# ---------------------------------------------------------------------------
# Notebook 10 — Final results
# ---------------------------------------------------------------------------
nb10 = [
    md("# 10 — Resultados Finales\n\n"
       "Consolida todos los resultados de la entrega final, produce curvas "
       "PR/ROC finales y una comparación visual entre los mejores modelos."),
    code(
        "import sys\n"
        "sys.path.insert(0, '..')\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve\n\n"
        "from src.config import FIGURES_DIR, TABLES_DIR\n\n"
        "FIGURES_DIR.mkdir(parents=True, exist_ok=True)\n"
        "TABLES_DIR.mkdir(parents=True, exist_ok=True)"
    ),
    md("## Consolidar tablas"),
    code(
        "files = [\n"
        "    'results_baseline.csv',\n"
        "    'results_ensemble.csv',\n"
        "    'results_smote.csv',\n"
        "    'results_kernel.csv',\n"
        "    'results_autoencoder.csv',\n"
        "    'results_tuned.csv',\n"
        "    'results_calibration.csv',\n"
        "    'results_temporal.csv',\n"
        "]\n"
        "tables = []\n"
        "for f in files:\n"
        "    path = TABLES_DIR/f\n"
        "    if path.exists():\n"
        "        tables.append(pd.read_csv(path, index_col=0))\n"
        "df_final = pd.concat(tables).sort_values('auc_pr', ascending=False)\n"
        "df_final.to_csv(TABLES_DIR/'results_final.csv')\n"
        "df_final"
    ),
    md("## Cargar scores finales"),
    code(
        "score_files = [\n"
        "    'scores_kernel.csv',\n"
        "    'scores_autoencoder.csv',\n"
        "    'scores_tuned_calibration.csv',\n"
        "]\n"
        "score_frames = [pd.read_csv(TABLES_DIR/f) for f in score_files if (TABLES_DIR/f).exists()]\n"
        "scores = score_frames[0][['y_true']].copy()\n"
        "for frame in score_frames:\n"
        "    for col in frame.columns:\n"
        "        if col != 'y_true' and col not in scores:\n"
        "            scores[col] = frame[col]\n"
        "y_true = scores['y_true'].to_numpy()\n"
        "scores.head()"
    ),
    md("## Figura — Curvas Precision-Recall finales"),
    code(
        "plot_models = [\n"
        "    'XGBoost tuned',\n"
        "    'Random Forest tuned',\n"
        "    'SVM RBF',\n"
        "    'Gaussian Process',\n"
        "    'Autoencoder',\n"
        "    'XGB tuned + calib sigmoid',\n"
        "]\n"
        "plot_models = [m for m in plot_models if m in scores.columns]\n"
        "fig, ax = plt.subplots(figsize=(6.5, 4.2))\n"
        "for name in plot_models:\n"
        "    s = scores[name].to_numpy()\n"
        "    precision, recall, _ = precision_recall_curve(y_true, s)\n"
        "    ap = average_precision_score(y_true, s)\n"
        "    ax.plot(recall, precision, lw=1.6, label=f'{name} (AP={ap:.3f})')\n"
        "ax.set_xlabel('Recall')\n"
        "ax.set_ylabel('Precision')\n"
        "ax.set_title('Curvas Precision-Recall finales')\n"
        "ax.legend(fontsize=8, loc='lower left')\n"
        "ax.grid(True, alpha=0.3)\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'pr_curves_final.pdf', bbox_inches='tight')\n"
        "plt.show()"
    ),
    md("## Figura — Curvas ROC finales"),
    code(
        "fig, ax = plt.subplots(figsize=(6.5, 4.2))\n"
        "for name in plot_models:\n"
        "    s = scores[name].to_numpy()\n"
        "    fpr, tpr, _ = roc_curve(y_true, s)\n"
        "    auc = roc_auc_score(y_true, s)\n"
        "    ax.plot(fpr, tpr, lw=1.6, label=f'{name} (AUC={auc:.3f})')\n"
        "ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.5)\n"
        "ax.set_xlabel('False Positive Rate')\n"
        "ax.set_ylabel('True Positive Rate')\n"
        "ax.set_title('Curvas ROC finales')\n"
        "ax.legend(fontsize=8, loc='lower right')\n"
        "ax.grid(True, alpha=0.3)\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURES_DIR/'roc_curves_final.pdf', bbox_inches='tight')\n"
        "plt.show()"
    ),
    md("## Figura — Calibración y comparación de Brier"),
    code(
        "calib_cols = [c for c in df_final.index if 'calib' in c]\n"
        "calib_df = df_final.loc[calib_cols, ['auc_pr', 'brier', 'log_loss']].dropna()\n"
        "if len(calib_df):\n"
        "    fig, ax = plt.subplots(figsize=(6, 3.5))\n"
        "    calib_df['brier'].sort_values().plot.barh(ax=ax, color='#55A868')\n"
        "    ax.set_xlabel('Brier score (menor es mejor)')\n"
        "    ax.set_title('Comparación de calibración probabilística')\n"
        "    fig.tight_layout()\n"
        "    fig.savefig(FIGURES_DIR/'calibration_brier_comparison.pdf', bbox_inches='tight')\n"
        "    plt.show()\n"
        "calib_df"
    ),
    md("## Exportar tabla LaTeX final"),
    code(
        "cols = [c for c in ['auc_pr', 'auc_roc', 'f1', 'precision', 'recall', 'precision_at_100', 'brier'] if c in df_final.columns]\n"
        "tex_df = df_final[cols].round(4)\n"
        "tex_df.index.name = 'Modelo'\n"
        "tex = tex_df.to_latex(\n"
        "    float_format='%.4f',\n"
        "    escape=True,\n"
        "    caption='Comparación final de modelos en el conjunto de prueba.',\n"
        "    label='tab:final-results',\n"
        ")\n"
        "with open(TABLES_DIR/'results_final.tex', 'w') as f:\n"
        "    f.write(tex)\n"
        "print(tex)"
    ),
]
save("10_final_results.ipynb", nb10)

print("\nTodos los notebooks generados en", NB_DIR)
