# honest-split · documentación interna

App Streamlit que lleva una tabla de datos desde la carga hasta un modelo entrenado y auditado:

| Fase | Qué hace | Código principal |
|---|---|---|
| 1 · Preprocesamiento | Carga, fija objetivo + corte train/test, outliers, nulos, guarda `datos_limpios` | `app.py:fase_preprocesamiento`, `fases/particion.py`, `fases/preprocesamiento.py` |
| 2 · EDA | Resumen y gráficos Plotly por tipo de variable | `app.py:fase_eda`, `fases/eda.py` |
| 3 · Machine Learning | Regresión / clasificación (clásicos + red Keras) o forecasting (ARIMA/SARIMA vs NeuralProphet) | `app.py:fase_ml`, `fases/ml.py`, `fases/entrenamiento.py`, `fases/red_neuronal.py`, `fases/forecasting.py` |
| Auditoría | JSON por experimento con entorno, pasos y huella de datos | `core/auditoria.py` |

Principio rector: **métricas honestas**. El test se aparta en la Fase 1, antes de reparar nada, y todo lo que "aprende" de los datos se ajusta solo con train.

## Arranque rápido

```bash
# Python 3.12 (NeuralProphet no funciona en 3.14)
uv venv --python 3.12 .venv
uv pip install -r requirements.txt --python .venv/bin/python
.venv/bin/python data/cargar_demo.py      # crea data/datos.db con data/*.csv
.venv/bin/streamlit run app.py
```

Datasets de ejemplo (`data/*.csv`, se cargan como tablas homónimas):

| Tabla | Columnas | Uso |
|---|---|---|
| `clientes` (400×5, 40 nulos en `region`) | `edad, ingreso, region, gasto, abandona` | regresión (`gasto`) y clasificación (`abandona`) |
| `ventas_mensuales` (84×2) | `mes, ventas` | forecasting mensual con estacionalidad |

## Índice

| Documento | Contenido |
|---|---|
| [arquitectura.md](arquitectura.md) | Módulos, flujo de datos, estado de sesión de Streamlit, diagrama |
| [fase1_preprocesamiento.md](fase1_preprocesamiento.md) | Partición, outliers, nulos (KNN + regla del codo), guardado |
| [fase2_eda.md](fase2_eda.md) | EDA |
| [fase3_ml.md](fase3_ml.md) | Supervisado: tipo de problema, codificación, transformaciones, modelos, red neuronal |
| [forecasting.md](forecasting.md) | Series temporales |
| [fuentes_de_datos.md](fuentes_de_datos.md) | SQLite local, archivos y BD remotas |
| [auditoria.md](auditoria.md) | JSON de experimento, artefactos, tablas de predicciones |
| [decisiones.md](decisiones.md) | Registro de decisiones (ADR breve) |
| [guia_para_ias.md](guia_para_ias.md) | Invariantes, cómo extender y cómo probar sin romper nada |
| [historial.md](historial.md) | Bloques A, B, C, D y fuentes de datos |

Esquema original del pipeline: [`../app.png`](../app.png).

> Estado a 2026-12-02: bloque D parte 1 en `main` (`0b72eb5`); carga desde archivos y BD remotas fusionada (`f717943`). Pendiente: bloque D parte 2 (forecasting con varios orígenes, MASE, intervalos, AR-Net; EDA escalable).
