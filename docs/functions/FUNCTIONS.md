# Funciones del Módulo `src/`

Documentación de las funciones públicas del paquete `src/`.

---

## `src/data_loader.py`

### `load_data(path) -> pd.DataFrame`

Carga el dataset `creditcard.csv` desde el path indicado.

| Parámetro | Tipo | Requerido | Default | Descripción |
|---|---|---|---|---|
| `path` | `Path \| str` | No | `DATA_PATH` (config.py) | Ruta al CSV. |

**Retorno:** `pd.DataFrame` con 31 columnas.

**Excepciones:**
- `FileNotFoundError` si el archivo no existe.

---

### `validate_dataset(df) -> None`

Valida la integridad del DataFrame cargado.

**Aserciones:**
- Forma exacta `(284807, 31)`.
- Columnas: `['Time', 'V1', ..., 'V28', 'Amount', 'Class']`.
- Sin valores `NaN`.
- Ratio de fraude entre 0.0015 y 0.002.

**Lanza `AssertionError`** si alguna aserción falla.

---

### `get_train_test_split(df, test_size=0.2, seed=42)`

Split estratificado entre conjuntos de entrenamiento y prueba.

| Parámetro | Tipo | Default | Descripción |
|---|---|---|---|
| `df` | `pd.DataFrame` | — | DataFrame con columna `Class`. |
| `test_size` | `float` | `0.2` | Fracción del conjunto de prueba. |
| `seed` | `int` | `42` | Semilla para reproducibilidad. |

**Retorno:** `X_train, X_test, y_train, y_test` (estratificado por `y`).

---

### `get_temporal_train_test_split(df, train_fraction=0.7)`

Split temporal ordenando por `Time`. Usa las primeras transacciones como entrenamiento y las últimas como prueba.

**Retorno:** `X_train, X_test, y_train, y_test` sin mezclar pasado y futuro.

---

## `src/preprocessing.py`

### `build_preprocessor() -> ColumnTransformer`

Construye un `ColumnTransformer` que aplica `RobustScaler` solo a `Time` y `Amount`.

**Decisión técnica:** `V1`–`V28` son componentes PCA ya centradas y no se re-escalan; aplicar otro scaler distorsionaría su varianza.

---

### `fit_transform_train_test(X_train, X_test)`

Ajusta el preprocesador en `X_train` y aplica la transformación a ambos splits.

**Retorno:** `(X_train_scaled, X_test_scaled, preprocessor)`.

---

## `src/metrics.py`

### `eval_classifier(y_true, y_pred, y_proba) -> dict`

Calcula un set completo de métricas para clasificación binaria.

**Retorno:** `dict` con claves `auc_pr`, `auc_roc`, `f1`, `precision`, `recall`, `tn`, `fp`, `fn`, `tp`.

---

### `precision_at_k(y_true, y_proba, k) -> float`

Precisión calculada sobre las `k` transacciones con mayor score.

**Caso de uso:** modela el escenario operativo donde un analista humano revisa las top-`k` transacciones más sospechosas por día.

**Excepciones:**
- `ValueError` si `k <= 0`.

---

### `pr_curve_data(y_true, y_proba)` / `roc_curve_data(y_true, y_proba)`

Wrappers sobre `sklearn.metrics.precision_recall_curve` y `roc_curve`. Retornan tuplas para graficar.

---

### `compare_models(results: dict) -> pd.DataFrame`

Convierte un diccionario `{nombre_modelo: dict_de_métricas}` a DataFrame ordenado por AUC-PR descendente.

---

### `find_best_threshold_by_f1(y_true, y_proba) -> tuple[float, float]`

Busca el umbral que maximiza F1 sobre la curva PR.

**Retorno:** `(umbral_óptimo, f1_máximo)`.

---

### `eval_scores(y_true, y_score, threshold=None, y_proba_for_loss=None, k=100) -> dict`

Evalúa scores continuos, no solo probabilidades. Sirve para `predict_proba`, `decision_function` de SVM y error de reconstrucción del autoencoder.

**Retorno:** métricas estándar más `threshold`, `precision_at_100` y, si se entrega probabilidad, `brier` y `log_loss`.

---

### `probability_losses(y_true, y_proba) -> dict`

Calcula Brier score y log loss para modelos probabilísticos o calibrados.

---

### `minmax_scale_scores(y_score) -> np.ndarray`

Escala scores arbitrarios a `[0, 1]` preservando el ranking. Útil para visualización, no para calibración formal.

---

## `src/models/baseline.py`

### `build_logreg(class_weight=None) -> LogisticRegression`

Construye una `LogisticRegression` con parámetros del proyecto (`max_iter=1000`, `solver='liblinear'`, `random_state=42`).

| Parámetro | Valor recomendado | Efecto |
|---|---|---|
| `class_weight=None` | LogReg estándar (vanilla) | Sin manejo de desbalance |
| `class_weight='balanced'` | LogReg balanceada | Penaliza errores en la clase minoritaria |

---

## `src/models/ensemble.py`

### `build_random_forest(class_weight='balanced') -> RandomForestClassifier`

Random Forest con 200 árboles, profundidad máxima 12 y paralelización completa.

---

### `build_xgboost(scale_pos_weight=None) -> XGBClassifier`

XGBoost con 300 estimadores, learning rate 0.1, `tree_method='hist'`.

| Parámetro | Recomendación | Notas |
|---|---|---|
| `scale_pos_weight` | `n_neg / n_pos ≈ 577` | Equivalente a `class_weight='balanced'` para boosting. |

---

## `src/models/resampling.py`

### `build_smote_logreg_pipeline(preprocessor) -> imblearn.Pipeline`

Pipeline `preprocessor → SMOTE → LogisticRegression`.

**CRÍTICO:** Usa `imblearn.pipeline.Pipeline` (no `sklearn.pipeline.Pipeline`) porque solo aquélla aplica el resampling exclusivamente durante `fit()` y no en `predict()`. Esto es indispensable para evitar leakage cuando se usa dentro de `cross_val_score`.

---

## `src/models/kernel.py`

### `stratified_subsample(X, y, n_samples, seed=42, include_all_positive=True)`

Genera un subsample reproducible conservando todos los ejemplos positivos por defecto y completando con negativos aleatorios.

### `build_svm_rbf(C=1.0, gamma='scale', class_weight='balanced', probability=False) -> SVC`

Construye un SVM con kernel RBF. En el proyecto se evalúa con `decision_function` y AUC-PR.

### `build_gaussian_process() -> GaussianProcessClassifier`

Construye un Gaussian Process Classifier compacto con kernel RBF fijo. Se usa con subsampling por costo cúbico.

---

## `src/models/autoencoder.py`

### `FraudAutoencoder(input_dim=30)`

Autoencoder fully connected `30 -> 16 -> 8 -> 16 -> 30`.

### `train_autoencoder(X_train, y_train, ...)`

Entrena el autoencoder solo con transacciones legítimas (`Class=0`) usando MSE, Adam y early stopping.

**Retorno:** `(modelo, historial)`.

### `reconstruction_errors(model, X) -> np.ndarray`

Calcula el MSE de reconstrucción por transacción. Un error mayor se interpreta como mayor anomalía.

---

## `src/models/calibration.py`

### `build_calibrated_classifier(estimator, method='sigmoid', cv=3)`

Envuelve un clasificador con `CalibratedClassifierCV`. `method='sigmoid'` corresponde a Platt scaling; `method='isotonic'` usa calibración isotónica.

---

## Historial de Cambios

| Fecha | Autor | Cambio |
|-------|-------|--------|
| 2026-05-22 | Francisco González | Creación inicial de todas las funciones documentadas. |
| 2026-06-04 | Francisco González | Documentación de modelos kernel, autoencoder, calibración, split temporal y métricas finales. |
