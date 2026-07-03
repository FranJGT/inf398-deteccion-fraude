# Detección de Anomalías en Transacciones con Tarjeta de Crédito

**INF398 — Introducción al Aprendizaje Automático**
Francisco González · Ingeniería Civil Informática · Universidad Técnica Federico Santa María

## Resumen

Proyecto académico cuyo objetivo es comparar múltiples familias de modelos de aprendizaje automático (regresión logística, SVM con kernels, Procesos Gaussianos, ensamblados y autoencoders) sobre el dataset *Credit Card Fraud Detection* de Kaggle (ULB). La meta es superar un AUC-PR de 0.80 en el conjunto de prueba, abordando el desbalance extremo del problema (0.17 % fraude).

## Estado actual — Entrega final (v0.2.0, 2026-06-04)

Implementado:
- Estructura completa del proyecto y pipeline reproducible (`src/`).
- Análisis exploratorio del dataset (`notebooks/01_eda.ipynb`).
- Modelos baseline: Regresión Logística (vanilla, con `class_weight='balanced'`, con SMOTE).
- Modelos de ensamblado: Random Forest, XGBoost.
- Modelos con kernel: SVM RBF y Gaussian Process Classifier con subsampling estratificado.
- Autoencoder PyTorch entrenado solo con transacciones legítimas como detector de anomalías.
- Tuning acotado de Random Forest/XGBoost con `RandomizedSearchCV`.
- Calibración de probabilidades con Platt/sigmoid e isotónica.
- Experimento de robustez con split temporal.
- Tabla comparativa con métricas AUC-PR, AUC-ROC, F1, recall, precision.
- Informe final en LaTeX en `entrega_final/informe_final.pdf`.
- Presentación final en `entrega_final/presentacion_final.pdf`.
- Presentación grabada disponible en Google Drive: <https://drive.google.com/file/d/1VtwIkmN6kQKl4FsIXjC9rXwrEo8QiiCk/view?usp=sharing>.

## Setup

```bash
# 1. Crear entorno virtual (opcional pero recomendado)
python3 -m venv venv
source venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Descargar el dataset (ver data/README.md)
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/ --unzip

# 4. Ejecutar notebooks en orden
jupyter notebook notebooks/
```

## Estructura del repositorio

```
.
├── data/                  # Dataset (no versionado)
├── src/                   # Código fuente del pipeline
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── metrics.py
│   └── models/
├── notebooks/             # Notebooks experimentales numerados
├── reports/               # Figuras y tablas para el informe
├── entrega_parcial/       # Informe parcial LaTeX + PDF
├── entrega_final/         # Informe final, presentación y bibliografía
├── models/                # Modelos serializados (no versionado)
└── docs/                  # Documentación (changelog, scripts, dataset)
```

## Reproducir resultados

```bash
# Ejecutar todos los notebooks de punta a cabo
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/02_preprocessing_baseline.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/03_ensemble_models.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/04_smote_comparison.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/05_results_summary.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/06_kernel_models.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/07_autoencoder_anomaly.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/08_tuning_calibration.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/09_temporal_split.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/10_final_results.ipynb --inplace

# Compilar el informe
(cd entrega_final && latexmk -pdf informe_final.tex)

# Compilar la presentación
(cd entrega_final && latexmk -pdf presentacion_final.tex)
```

## Entrega final

- Repositorio GitHub: <https://github.com/FranJGT/inf398-deteccion-fraude>
- Informe escrito: `entrega_final/informe_final.pdf`
- Fuente LaTeX del informe: `entrega_final/informe_final.tex`
- Presentación presencial: `entrega_final/presentacion_final.pdf`
- Presentación grabada: <https://drive.google.com/file/d/1VtwIkmN6kQKl4FsIXjC9rXwrEo8QiiCk/view?usp=sharing>

El dataset `creditcard.csv`, los modelos serializados y el video local no se versionan como archivos pesados. El dataset se obtiene siguiendo `data/README.md`, y el video se entrega mediante enlace.

## Licencia y atribución

Trabajo académico. Dataset: *Credit Card Fraud Detection* publicado por el Machine Learning Group (ULB) en Kaggle, licencia [DbCL v1.0](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
