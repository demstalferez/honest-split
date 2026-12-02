# Registro de decisiones

Formato: decisión · motivo · alternativas descartadas. Tomadas con el usuario; preguntar antes de revertir cualquiera.

## D01 · Objetivo y corte train/test al principio de la Fase 1
- **Decisión**: `__particion` (20 % test) se fija antes de reparar. Temporal si hay fecha; si no aleatorio con semilla y estratificado en clasificación.
- **Motivo**: sin esto la imputación veía el test y el R² de test salía inflado ~2× (verificado en el bloque A).
- **Descartado**: partir en la Fase 3 (fuga ya producida); partir sin estratificar.

## D02 · Todo lo que se ajusta, solo con train
- **Decisión**: límites de outliers, Isolation Forest, medias/medianas/modas, KNN de imputación, codificadores, transformaciones y escaladores se ajustan con train y se aplican a train y test. El objetivo nunca se imputa ni se usa como feature. "eliminar" outliers solo borra filas de train.
- **Motivo**: evitar fuga de datos; borrar filas de test sería elegir con qué se evalúa.
- **Descartado**: reparar sobre todo el dataset.

## D03 · Método de outliers según la distribución
- **Decisión**: Shapiro (muestra 500) → normal: Z-score robusto (mediana/MAD, umbral 3.5); no normal: IQR; o Isolation Forest (multivariante). Acción elegida en la app. Solo columnas continuas.
- **Motivo**: Z clásico se enmascara con los propios outliers; IQR sobre 0/1 marcaba la clase minoritaria entera.
- **Descartado**: Z con media/desviación; tratar todas las numéricas.

## D04 · Nulos por columna con umbral 6 %
- **Decisión**: <6 % media (simétrica) / mediana (sesgada) / moda; ≥6 % KNN regresor (numéricas) o clasificador (categóricas y discretas). k por regla del codo promediada en 3 cortes, sobre el mínimo acumulado y con tolerancia de curva plana. Fallback a mediana/moda con <50 valores conocidos o sin features.
- **Motivo**: con muchos nulos un relleno constante distorsiona; el clasificador reparte los huecos entre categorías.
- **Descartado**: `KNNImputer` con k fijo; codo de un solo corte (k inestable).

## D05 · Codificación por cardinalidad y modelo
- **Decisión**: ≤15 categorías one-hot; más → ordinal en árboles, `TargetEncoder` (cross-fitting) en lineal/KNN/SVM/red y en el KNN de imputación; columnas tipo ID excluidas con aviso.
- **Motivo**: etiquetas 0..n inventan un orden que los modelos de distancia leen como magnitud; one-hot con cientos de categorías explota columnas.
- **Descartado**: one-hot siempre; ordinal siempre.

## D06 · Transformaciones de variables asimétricas
- **Decisión**: log1p (≥0) o Yeo-Johnson (con negativos) si |skew|>1 o max/min>100, sugeridas con train, visibles y desactivables. Objetivo vía `TransformedTargetRegressor` (métricas en escala original). Features solo en modelos no-árbol.
- **Motivo**: lineales, KNN, SVM y red sufren con colas largas; a un árbol no le afecta.
- **Descartado**: aplicarlas siempre o en silencio.

## D07 · Tipo de problema sugerido y confirmado
- **Decisión**: num → regresión (≤10 únicos → clasificación sugerida), categórico/bool → clasificación, fecha + num → forecasting posible. El usuario confirma.
- **Motivo**: el dtype acierta casi siempre pero no siempre (códigos numéricos).

## D08 · Batería clásica + red, con referencia
- **Decisión**: lineal/logística, árbol, RF, HistGB, KNN, SVM (+ variantes balanceadas si minoritaria <20 %) y MLP Keras 3/PyTorch. CV 5 folds + test 20 %. RMSE / F1 macro. Referencia dummy/naive que nunca gana; aviso si el ganador no la supera un 5 %.
- **Motivo**: comparación justa (mismos folds) y honestidad sobre si el modelo aporta algo.
- **Descartado**: accuracy como métrica (engaña con desbalanceo); RNN/LSTM por ahora.

## D09 · Early stopping revisado
- **Decisión**: validación barajada y estratificada, `min_delta`, `ReduceLROnPlateau`, reentreno con todo train durante la mejor época.
- **Motivo**: `validation_split` tomaba las últimas filas sin barajar; la red entrenaba con 64 % frente al 80 % de los clásicos.

## D10 · Formatos de modelo
- **Decisión**: Keras en `.keras` (**nunca `.h5`**); sklearn/ARIMA en joblib (`compress=3`); NeuralProphet con su `save` (`.np`). Predicciones en SQLite.
- **Motivo**: `.h5` es legado en Keras 3; un RF sin comprimir pasaba de 700 MB.

## D11 · Forecasting
- **Decisión**: frecuencia detectada de forma robusta; fechas repetidas según elección (suma/media/filtro); ARIMA o SARIMA según STL + ACF con `auto_arima`; NeuralProphet; naive y naive estacional de referencia; horizonte con slider.
- **Motivo**: `infer_freq` falla con un hueco; SARIMA sin estacionalidad real sobreajusta.

## D12 · Auditoría JSON por experimento
- **Decisión**: entorno (versiones, commit git, semillas), huella por paso, escritura atómica, JSON estándar sin NaN, número de entrenamiento reservado.
- **Motivo**: reproducibilidad y trazabilidad.

## D13 · Fuentes externas como copia local
- **Decisión**: archivos y tablas remotas se importan como tabla nueva en la SQLite local; BD remota solo lectura; credenciales solo en memoria, nunca en disco ni en auditoría.
- **Motivo**: el pipeline tiene una única entrada; no se toca producción; no se filtran secretos.
- **Descartado**: trabajar en vivo sobre la BD remota.

## D14 · Entorno y pins
- **Decisión**: Python 3.12, venv con `uv`.

| Pin | Motivo (según `requirements.txt`) |
|---|---|
| `numpy>=1.26,<2` | NeuralProphet exige numpy <2 y eso arrastra los demás pins |
| `pyarrow>=17,<24` | pyarrow 24+ (dependencia de Streamlit) exige numpy 2 |
| `pandas>=2.2,<3` | NeuralProphet usa `Series.view`, eliminado en pandas 3 |
| `torch>=2.2,<2.6` | NeuralProphet no soporta `torch.load(weights_only=True)`, por defecto desde 2.6 |
| Python 3.12 | NeuralProphet no funciona en 3.14 |

## D15 · Estado de la app
- **Decisión**: `cambiar_datos` único punto de cambio + versión; resultados ligados a `clave_resultado`; Fase 3 exige guardar; recargar pide confirmación; widgets `w_*` persistentes.
- **Motivo**: se mostraban métricas de datos o parámetros anteriores.

## D16 · Forma de trabajar
- Las dudas de diseño se preguntan **de una en una**, con opción recomendada + alternativas + campo libre.
- Commits directos en `main`, **uno por bloque**, probado antes.
