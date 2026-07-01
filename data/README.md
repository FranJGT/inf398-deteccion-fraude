# Dataset — Credit Card Fraud Detection

## Fuente

- **Nombre:** Credit Card Fraud Detection
- **Publicado por:** Machine Learning Group, Université Libre de Bruxelles (ULB)
- **Plataforma:** Kaggle
- **URL:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Licencia:** Database Contents License (DbCL) v1.0

## Descarga

### Opción A — Kaggle CLI (recomendada)

Requiere haber configurado las credenciales de Kaggle en `~/.kaggle/kaggle.json` (descargables desde el perfil de Kaggle → Account → Create New API Token).

```bash
cd data/
kaggle datasets download -d mlg-ulb/creditcardfraud --unzip
```

Esto producirá el archivo `creditcard.csv` (~150 MB).

### Opción B — Descarga manual

1. Ingresar a https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Descargar el ZIP y descomprimir.
3. Colocar `creditcard.csv` en este directorio (`data/creditcard.csv`).

## Validación

Tras la descarga, verificar:

```python
import pandas as pd
df = pd.read_csv("data/creditcard.csv")
assert df.shape == (284807, 31)
assert abs(df["Class"].mean() - 0.00173) < 1e-4
```

## Descripción de variables

| Columna | Tipo | Descripción |
|---|---|---|
| `Time` | float64 | Segundos transcurridos desde la primera transacción del dataset. |
| `V1`–`V28` | float64 | 28 componentes principales (PCA) sobre las variables originales (monto, comercio, ubicación, historial). Las variables originales no se publican por confidencialidad. |
| `Amount` | float64 | Monto de la transacción en euros. |
| `Class` | int64 | 0 = transacción legítima · 1 = fraude. |

## Notas

- Período cubierto: dos días de septiembre de 2013.
- Origen: titulares europeos de tarjetas de crédito.
- Total: 284 807 transacciones, de las cuales 492 (0.172 %) son fraude.
- El archivo NO se versiona en el repositorio (ver `.gitignore`).
