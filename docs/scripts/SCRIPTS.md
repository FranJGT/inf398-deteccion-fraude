# Scripts y Utilidades

Documentación de los scripts ejecutables del proyecto.

---

## `_make_notebooks.py`

### Información General

- **Fecha Creación:** 2026-05-22
- **Última Modificación:** 2026-05-22
- **Autor:** Francisco González
- **Versión:** v0.2.0

### Propósito

Generador programático de los 10 notebooks experimentales del proyecto usando `nbformat`. Permite versionar las celdas como código Python plano y re-generar los notebooks de forma reproducible.

### Uso

```bash
python _make_notebooks.py
```

### Parámetros

No recibe argumentos. Lee las constantes desde el propio archivo y escribe a `notebooks/`.

### Ejemplo

```bash
cd /Users/fran/Desktop/introduccion/proyecto
python _make_notebooks.py
# Output:
#   ✓ notebooks/01_eda.ipynb
#   ✓ notebooks/02_preprocessing_baseline.ipynb
#   ✓ notebooks/03_ensemble_models.ipynb
#   ✓ notebooks/04_smote_comparison.ipynb
#   ✓ notebooks/05_results_summary.ipynb
#   ✓ notebooks/06_kernel_models.ipynb
#   ✓ notebooks/07_autoencoder_anomaly.ipynb
#   ✓ notebooks/08_tuning_calibration.ipynb
#   ✓ notebooks/09_temporal_split.ipynb
#   ✓ notebooks/10_final_results.ipynb
```

### Dependencias

- `nbformat` (incluido con Jupyter).

### Notas

Sobrescribe los notebooks existentes. Ejecutar antes de `jupyter nbconvert --execute`.

---

## Pipeline de Ejecución (notebooks)

La ejecución de los notebooks en orden produce todos los resultados de la entrega parcial.

### Uso

```bash
for nb in notebooks/*.ipynb; do
  jupyter nbconvert --to notebook --execute "$nb" --inplace --ExecutePreprocessor.timeout=900
done
```

### Orden de Ejecución

| Orden | Notebook | Salidas |
|---|---|---|
| 1 | `01_eda.ipynb` | `reports/figures/{class,amount,time,correlation_with_class}_distribution.pdf` |
| 2 | `02_preprocessing_baseline.ipynb` | `reports/tables/results_baseline.csv` |
| 3 | `03_ensemble_models.ipynb` | `reports/tables/results_ensemble.csv`, `models/{random_forest,xgboost}.pkl`, `reports/figures/feature_importance.pdf` |
| 4 | `04_smote_comparison.ipynb` | `reports/tables/results_smote.csv` |
| 5 | `05_results_summary.ipynb` | `reports/tables/results_summary.{csv,tex}`, `reports/figures/{pr_curves,roc_curves}_comparison.pdf`, `reports/figures/confusion_matrix_best.pdf` |
| 6 | `06_kernel_models.ipynb` | `reports/tables/results_kernel.csv`, `reports/tables/scores_kernel.csv`, `models/{svm_rbf,gaussian_process}.pkl` |
| 7 | `07_autoencoder_anomaly.ipynb` | `reports/tables/results_autoencoder.csv`, `reports/tables/scores_autoencoder.csv`, `reports/figures/autoencoder_reconstruction_error.pdf`, `models/autoencoder.pt` |
| 8 | `08_tuning_calibration.ipynb` | `reports/tables/results_{tuned,calibration}.csv`, `reports/tables/scores_tuned_calibration.csv`, tuned/calibrated models |
| 9 | `09_temporal_split.ipynb` | `reports/tables/results_temporal.csv`, `reports/tables/scores_temporal.csv` |
| 10 | `10_final_results.ipynb` | `reports/tables/results_final.{csv,tex}`, `reports/figures/{pr_curves_final,roc_curves_final,calibration_brier_comparison}.pdf` |

### Tiempos Aproximados (Mac M-series)

- EDA: <10 s
- LogReg + CV: ~30 s
- RF + XGBoost: ~90 s
- SMOTE: ~60 s
- Resumen: ~60 s
- Kernel models, autoencoder, tuning y calibración: dependen del equipo; en la configuración final usan subsampling/fallbacks para mantenerse reproducibles.
- **Total esperado:** varios minutos; `08_tuning_calibration.ipynb` suele ser el notebook más costoso.

---

## Compilación del Informe LaTeX

### Uso

```bash
cd entrega_final/
latexmk -pdf -interaction=nonstopmode informe_final.tex
```

### Limpieza

```bash
latexmk -C  # elimina .aux, .bbl, .log, .out, etc.
```

### Dependencias

- TeX Live 2026 o superior.
- Paquetes: `babel`, `geometry`, `graphicx`, `booktabs`, `amsmath`, `hyperref`, `algorithm`, `algpseudocode`, `tikz`, `caption`, `microtype`, `xcolor`.

---

## Historial de Cambios

| Fecha | Versión | Autor | Cambio |
|-------|---------|-------|--------|
| 2026-05-22 | v0.1.0 | Francisco González | Creación de `_make_notebooks.py` y documentación del pipeline. |
| 2026-06-04 | v0.2.0 | Francisco González | Extensión a notebooks finales 06–10 y documentación de la entrega final. |
