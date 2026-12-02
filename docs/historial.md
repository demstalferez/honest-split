# Historial

| Commit | Bloque | Resumen |
|---|---|---|
| `8411ea8` | — | Initial commit |
| `b16a280` | Base | Pipeline por fases: Shapiro, outliers IQR/Z/Isolation Forest, nulos <6 % simple / ≥6 % KNN con codo, EDA Plotly, clásicos + Keras/torch, ARIMA/SARIMA vs NeuralProphet, auditoría JSON, `app.png` |
| `2a3e98c` | **A** | Métricas honestas |
| `e58a6a1` | **B** | Fallos que rompían la app o corrompían datos |
| `adfa1fb` | — | `.gitignore` ampliado (entornos, cachés, Lightning, secretos, editores) |
| `6bed920` | — | Datasets demo CSV + `data/cargar_demo.py` |
| `fb95c66` | **C** | Estado de la app y auditoría reproducible |
| `0b72eb5` | **D (1)** | Codificación, transformaciones, red neuronal y métricas |
| `a6b62ed` → `f717943` | Fuentes | Carga desde archivos y BD remotas (fusionada) |
| `7e95d5b` | — | Privacidad: `.gitignore` y rutas relativas en la auditoría |

## Bloque A · Métricas honestas (`2a3e98c`)
- Objetivo y corte train/test en la Fase 1, antes de reparar (`fases/particion.py`).
- Outliers, Isolation Forest, estadísticos y KNN aprenden solo de train, sin el objetivo. El objetivo no se imputa. "eliminar" solo en train.
- Fase 3 respeta el corte; descarta `<objetivo>_outlier`.
- Referencias que nunca ganan (dummy; naive y naive estacional) con aviso.
- SVR con objetivo escalado.
- Verificado: el R² inflado ~2× coincide ahora con un `KNNImputer` ajustado solo en train.

## Bloque B · Robustez (`e58a6a1`)
- Preprocesamiento: columnas sin valores en train se descartan; KNN categórico vía `factorize` (conserva tipo); discretas imputadas como categóricas y fuera de IQR/Z; constantes fuera de outliers; IDs/texto libre fuera del KNN.
- ML: ±inf → nulo; categóricas a texto uniforme; `SimpleImputer` de seguridad; modelo que falla no tumba al resto; regresión solo con objetivo numérico; mínimo de filas; Keras forzado a torch.
- Forecasting: frecuencia robusta a huecos; remuestreo de eventos irregulares; fechas repetidas suma/media/filtro; errores claros en series cortas/constantes; d ≤1 en series cortas; ARIMA y NeuralProphet independientes; % interpolado.

## Bloque C · Estado y auditoría (`fb95c66`)
- `cambiar_datos()` + versión + "sin guardar"; resultados ligados a `clave_resultado`; Fase 3 exige guardar; recarga con confirmación; widgets `w_*`.
- Isolation Forest marca `iforest_outlier`.
- Auditoría: entorno (versiones, git, semillas), huella por paso, índices eliminados, valores de imputación, origen; JSON estándar y escritura atómica; número de entrenamiento reservado.
- SQLite: conexiones que se cierran, nombres citados, conversión de texto numérico y fechas con guion, zonas → UTC.

## Bloque D · parte 1 (`0b72eb5`)
- `fases/codificacion.py` (nuevo): one-hot ≤15, ordinal/TargetEncoder por familia, exclusión de IDs; usado en `ml.preprocesador` y en el KNN de imputación (sustituye al antiguo `MAX_CATEGORIAS_FEATURE = 50`).
- `fases/transformaciones.py` (nuevo) + `app.py:editor_transformaciones`: log1p / Yeo-Johnson sugeridas y desactivables.
- Outliers: Z-score robusto (mediana/MAD, 3.5) en vez de media ± 3σ; Shapiro con muestra de 500 (antes 5000).
- Codo: 3 repeticiones promediadas, mínimo acumulado, tolerancia de curva plana, fallback con <50 conocidos, submuestreo.
- Red: early stopping revisado, pesos por clase, ancho según nº de features, AdamW, reentreno con todo train, transformación del objetivo, progreso por fold.
- Métricas de test: balanced accuracy, ROC-AUC, informe por clase; expander "Cómo se prepararon los datos".
- Modelos: árbol con `min_samples_leaf=5`, RF con `min_samples_leaf=2` y `max_samples` en datos grandes, variantes balanceadas; joblib con `compress=3`.
- Objetivo en log1p con corrección de smearing de Duan (`transformaciones.RegresorLog`).
- Fugas corregidas: `<objetivo>_outlier` fuera de las features de imputación; recortar el objetivo solo en train; one-hot de imputación solo con categorías de train.

**Pendiente (parte 2):** forecasting con varios orígenes y MASE, intervalos de predicción, AR-Net en NeuralProphet, reutilizar el orden ARIMA al reentrenar; EDA escalable (muestreo, caché).

## Fuentes de datos (`a6b62ed`, fusionada en `f717943`)
`core/fuentes.py` + cambios en la Fase 1 de `app.py` + dependencias. Ver [fuentes_de_datos.md](fuentes_de_datos.md). Se fusionó sin conflictos; tras fusionar pasaron la prueba de punta a punta y sus 147 comprobaciones.
