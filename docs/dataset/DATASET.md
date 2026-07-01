# Dataset — Credit Card Fraud Detection

## Información General

- **Fecha de incorporación:** 2026-05-22
- **Versión:** v0.1.0
- **Tipo:** `[FEATURE]`
- **Nombre:** Credit Card Fraud Detection
- **Fuente:** [Kaggle — mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Publicador:** Machine Learning Group, Université Libre de Bruxelles (ULB)
- **Licencia:** Database Contents License (DbCL) v1.0

## Descripción

Dataset de transacciones reales de tarjetas de crédito de titulares europeos durante dos días de septiembre de 2013. Es el benchmark más usado en la literatura para detección de fraude en transacciones financieras debido a su disponibilidad pública y su realismo (datos reales, no sintéticos).

## Razón de uso

Cumple todos los criterios del proyecto:
1. **Realismo:** transacciones reales, no datos sintéticos.
2. **Desbalance extremo:** 0.17 % fraude — escenario representativo del problema.
3. **Tamaño suficiente:** 284 807 muestras, adecuado para entrenar modelos complejos.
4. **Reproducibilidad:** permite comparar resultados con la literatura existente.
5. **Confidencialidad resuelta:** features ya anonimizadas via PCA por los publicadores.

## Esquema

### Estructura

| Columna | Tipo | Nullable | Descripción |
|---|---|---|---|
| `Time` | `float64` | No | Segundos transcurridos desde la primera transacción del periodo. |
| `V1`–`V28` | `float64` | No | 28 componentes principales (PCA) de las features originales (monto, comercio, ubicación, historial, etc.), centradas y con varianza unitaria aproximada. Las features crudas no se publican por confidencialidad. |
| `Amount` | `float64` | No | Monto de la transacción en euros. Distribución con cola larga y outliers. |
| `Class` | `int64` | No | Variable objetivo binaria: 0 = legítima, 1 = fraude. |

### Estadísticas Globales

| Estadística | Valor |
|---|---|
| Número total de transacciones | 284 807 |
| Número de fraudes | 492 |
| Ratio de fraude | 0.001728 (~0.17 %) |
| Período cubierto | ~48 horas (2 días) |
| Origen geográfico | Europa |
| Año | 2013 (septiembre) |

## Procedimiento de Descarga

### Opción A — Kaggle CLI

```bash
cd data/
kaggle datasets download -d mlg-ulb/creditcardfraud --unzip
```

Requiere `~/.kaggle/kaggle.json` con credenciales API válidas.

### Opción B — Descarga Manual

1. Acceder a https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Descargar el ZIP y descomprimir.
3. Mover `creditcard.csv` a `data/`.

## Validación al Cargar

La función `validate_dataset()` en `src/data_loader.py` aplica las siguientes aserciones automáticas:

```python
assert df.shape == (284_807, 31)
assert list(df.columns) == ['Time', 'V1', ..., 'V28', 'Amount', 'Class']
assert df.isna().sum().sum() == 0
assert 0.0015 < df['Class'].mean() < 0.002
```

## Preprocesamiento Aplicado

| Paso | Detalle | Razón |
|---|---|---|
| Split estratificado 80/20 | `train_test_split(stratify=y, random_state=42)` | Garantiza ~98 fraudes en test |
| Escalado `RobustScaler` | Solo `Time` y `Amount` | `Amount` tiene cola larga y outliers |
| (Opcional) SMOTE | Inserto en `imblearn.Pipeline`, dentro de folds de CV | Evita leakage de muestras sintéticas |

## Particiones Resultantes

| Subset | Tamaño | Fraudes |
|---|---|---|
| Entrenamiento | 227 845 | 394 |
| Prueba | 56 962 | 98 |

## Impacto

- [x] **Modelado:** dataset base de todos los notebooks y modelos.
- [x] **Métricas:** la magnitud del desbalance (1:580) dicta la elección de AUC-PR como métrica principal.
- [x] **Reproducibilidad:** el dataset es público y la descarga está automatizada.

## Limitaciones Conocidas

1. **Estacionariedad temporal:** solo 2 días → no permite estudiar concept drift a largo plazo.
2. **Features no interpretables:** V1–V28 son PCA, no es posible interpretar qué representa cada una.
3. **Sesgo geográfico:** solo transacciones europeas de un proveedor específico.
4. **Antigüedad:** datos de 2013 → patrones de fraude han evolucionado desde entonces.

## Rollback

Eliminar `data/creditcard.csv`. Para volver a obtenerlo, repetir el procedimiento de descarga.

## Notas Adicionales

- El archivo CSV no se versiona en el repositorio (`.gitignore`) debido a su tamaño (~150 MB) y a que es propiedad de Kaggle.
- La integridad del archivo se verifica indirectamente vía `validate_dataset()`. Para integridad por hash, comparar el SHA-256 del CSV con el publicado en Kaggle.

## Historial de Cambios

| Fecha | Autor | Cambio |
|-------|-------|--------|
| 2026-05-22 | Francisco González | Incorporación inicial del dataset y documentación. |
