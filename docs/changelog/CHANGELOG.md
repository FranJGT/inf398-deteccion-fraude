# Changelog

Todos los cambios notables del proyecto se documentan en este archivo.
Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.0.0/) y versionado semántico ([SemVer](https://semver.org/lang/es/)).

## [Unreleased]

Sin cambios pendientes registrados.

---

## [0.2.0] - 2026-06-04

Entrega final del proyecto. Completa las familias de modelos pendientes, agrega calibración/tuning, un split temporal y el informe final.

### Added — `[FEATURE]`

- **Modelos con kernel**:
  - SVM con kernel RBF, `class_weight='balanced'`, `RandomizedSearchCV` acotado y subsampling estratificado.
  - Gaussian Process Classifier con kernel RBF fijo y subsampling estratificado.
- **Autoencoder PyTorch** entrenado únicamente sobre transacciones legítimas; usa error de reconstrucción como score de anomalía.
- **Calibración de probabilidades** para Random Forest y XGBoost con métodos sigmoid/Platt e isotónico.
- **Tuning acotado** para Random Forest y XGBoost usando `average_precision` como objetivo.
- **Split temporal** 70/30 para medir robustez fuera del split estratificado.
- **Notebooks finales** `06_kernel_models.ipynb` a `10_final_results.ipynb`.
- **Informe final** en `entrega_final/informe_final.tex` y `entrega_final/informe_final.pdf`.

### Changed — `[DOCS]`

- README actualizado a estado de entrega final.
- Documentación de funciones y scripts extendida para notebooks 06–10.
- `requirements.txt` ahora declara `torch` y rangos compatibles con XGBoost/imbalanced-learn instalados.

### Notas de costo computacional

- SVM conserva todos los fraudes de entrenamiento y usa 10k muestras totales como fallback práctico frente al objetivo inicial de 20k.
- Gaussian Process usa 2k muestras totales como fallback frente al objetivo inicial de 5k, debido a costo cúbico y memoria de la matriz de Gram.

---

## [0.1.0] - 2026-05-22

Primera entrega parcial del proyecto. Establece la estructura del repositorio y un pipeline reproducible que cubre tres familias de modelos: regresión logística, Random Forest y XGBoost.

### Added — `[FEATURE]`

- **Estructura del proyecto** completa: `src/`, `notebooks/`, `data/`, `reports/`, `entrega_parcial/`, `docs/`, `models/`.
- **Módulo `src/`** con utilidades reutilizables:
  - `src/config.py`: constantes globales (`SEED=42`, paths, hiperparámetros).
  - `src/data_loader.py`: carga, validación y split estratificado del dataset.
  - `src/preprocessing.py`: `RobustScaler` aplicado solo a `Time` y `Amount`.
  - `src/metrics.py`: AUC-PR, AUC-ROC, F1, precision\@k, matriz de confusión.
  - `src/models/baseline.py`: regresión logística (vanilla y balanceada).
  - `src/models/ensemble.py`: Random Forest y XGBoost.
  - `src/models/resampling.py`: pipeline con SMOTE inserto en CV.
- **Notebooks experimentales** (5):
  - `01_eda.ipynb`: análisis exploratorio con 4 figuras.
  - `02_preprocessing_baseline.ipynb`: regresión logística vanilla y balanceada + CV.
  - `03_ensemble_models.ipynb`: Random Forest y XGBoost.
  - `04_smote_comparison.ipynb`: pipeline con SMOTE.
  - `05_results_summary.ipynb`: consolidación de resultados, curvas PR/ROC, matriz de confusión.
- **Informe parcial** en LaTeX (`entrega_parcial/informe_parcial.tex`) compilado a PDF de 5 páginas con 7 secciones.
- **Bibliografía** en BibTeX con 9 referencias clave.
- **Documentación** de scripts, funciones, dataset y changelog en `docs/`.
- **Reproducibilidad**: `requirements.txt` con versiones fijadas, `random_state=42` consistente.

### Métricas alcanzadas

| Modelo                          | AUC-PR | AUC-ROC | F1     | Recall |
|---------------------------------|--------|---------|--------|--------|
| **XGBoost**                     | 0.8832 | 0.9694  | 0.8691 | 0.8469 |
| Random Forest                   | 0.8373 | 0.9862  | 0.8229 | 0.8061 |
| LogReg (vanilla)                | 0.7455 | 0.9576  | 0.7241 | 0.6429 |
| LogReg + SMOTE                  | 0.7249 | 0.9714  | 0.1109 | 0.9184 |
| LogReg + `class_weight=balanced`| 0.7189 | 0.9721  | 0.1144 | 0.9184 |

**XGBoost supera la meta del proyecto** (AUC-PR ≥ 0.80) con 0.883.

### Configuración del entorno

- Python 3.13.7 (kernel Jupyter) / 3.14.3 (sistema).
- Bibliotecas: numpy 2.2.6, pandas 2.3.3, scikit-learn 1.6.1, xgboost 3.1.1, imbalanced-learn 0.14.1.

### Impacto

- Backend: pipeline reusable que permite agregar nuevos modelos sin tocar EDA/preprocesamiento.
- Documentación: cubre todos los aspectos del proyecto, listo para extensión en entrega final.

### Rollback

Reverter a estado anterior elimina el código completo, ya que es la versión inicial. Conservar el PDF de la entrega previa (`definicion_proyecto_INF398 (1).pdf`).
