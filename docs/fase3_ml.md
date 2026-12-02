# Fase 3 · Machine Learning (supervisado)

UI: `app.py:fase_ml` → `ml_supervisado` o `ml_forecasting` ([forecasting.md](forecasting.md)).
Requisitos: objetivo fijado en la Fase 1 y datos guardados.

## Tipo de problema (`ml.sugerir_problema`)

Sugerido por el dtype del objetivo y **confirmado por el usuario** con un radio.

| Objetivo | Sugerencia | Opciones ofrecidas |
|---|---|---|
| bool / texto | clasificación | solo clasificación |
| numérico con ≤10 valores únicos (`MAX_CLASES`) | clasificación | clasificación, regresión |
| numérico continuo | regresión | clasificación, regresión |
| numérico (no bool) + hay columna datetime | — | se añade forecasting |

## Preparación (`ml.preparar_xy`, `ml.separar`)

- Descarta filas sin objetivo. Quita de X: objetivo, `__particion` y `<target>_outlier` (derivada del objetivo → fuga).
- Fechas → `_anio`, `_mes`, `_dia_semana`. ±inf → NaN. Categóricas → texto uniforme (nulos siguen nulos).
- Respeta el corte de la Fase 1; sin `__particion`, 80/20 aleatorio (estratificado en clasificación).
- CV: `StratifiedKFold` si cada clase tiene ≥5 filas en train, si no `KFold`; 5 folds, barajado, semilla 0.
- Mínimo: 10 filas de train y ≥1 de test (`entrenamiento.entrenar_supervisado`).

## Codificación de categóricas (`fases/codificacion.py`, bloque D)

| Categoría | Árboles (árbol, RF, HistGB) | Distancia/pesos (lineal, logística, KNN, SVM, red) |
|---|---|---|
| ≤15 categorías (`MAX_ONEHOT`) | one-hot | one-hot |
| >15 | `OrdinalEncoder` (desconocida/nula = −1) | `TargetEncoder` (cross-fitting interno de sklearn) + escalado |
| tipo ID (únicos/filas ≥0.9 con ≥20 filas) | excluida | excluida |

`ml.familia(nombre)` decide la familia por el nombre del modelo (`ml.FAMILIA_ARBOL`). El resumen (`cod.describir`) se muestra en "Cómo se prepararon los datos" y va a la auditoría.

## Preprocesador (`ml.preprocesador`)

`ColumnTransformer` dentro del `Pipeline` de cada modelo (se ajusta dentro de cada fold → sin fuga en CV):

- numéricas: `SimpleImputer(median)` de seguridad + `StandardScaler`
- numéricas transformadas (solo no-árboles): imputador + log1p/Yeo-Johnson + escalado
- one-hot: imputador moda + `OneHotEncoder(handle_unknown="ignore")`
- alta cardinalidad: imputador `"__nulo__"` + codificador según familia (+ escalado si no es árbol)
- columnas no nombradas (ID) se descartan

## Transformaciones (`fases/transformaciones.py`, bloque D)

- `ml.sugerir_transformaciones` → `tr.plan` con **solo filas de train**.
- Se propone si la numérica tiene >10 únicos, ≥8 datos y (\|skew\| > 1 o, siendo ≥0, max/min de los positivos > 100).
- Método: `log1p` si todos los valores ≥0 (con recorte a 0 en test, `_log1p_seguro`), si no `yeo-johnson`.
- UI: `app.py:editor_transformaciones` muestra un `st.data_editor` con la columna `aplicar` para desactivar cada una.
- Features: solo modelos no-árbol (a un árbol una transformación monótona no le cambia nada).
- Objetivo (regresión): `tr.envolver_objetivo` → `TransformedTargetRegressor` (no a la referencia). En la red: `tr.aplicar_y`/`tr.invertir_y`. **Métricas y predicciones en escala original.**
- Las transformaciones elegidas forman parte de `clave_resultado`.

## Batería de modelos (`ml.modelos_clasicos`)

| Regresión | Clasificación |
|---|---|
| Regresión lineal | Regresión logística (`max_iter=1000`) |
| Árbol (`min_samples_leaf=5`) | Árbol (`min_samples_leaf=5`) |
| Random Forest (`min_samples_leaf=2`, `max_samples=0.5` si >50 000 filas) | Random Forest |
| Gradient Boosting (`HistGradientBoosting`) | Gradient Boosting |
| KNN | KNN |
| SVM: `TransformedTargetRegressor(SVR, StandardScaler)` (SVR necesita y escalada) | SVM (`SVC`) |
| `Referencia (dummy)`: media | `Referencia (dummy)`: clase mayoritaria |
| | Si la clase minoritaria <20 %: + logística, RF y HistGB `(balanceado)` |

SVM se omite con >10 000 filas. + **Red neuronal (Keras)** si el checkbox `w_incluir_red` está marcado.

## Evaluación y ganador

- `ml.evaluar_clasicos`: `cross_val_score` en train, `error_score=nan`; un modelo que falla queda en la tabla con su `error` y no tumba a los demás.
- Métrica de selección (`ml.metrica`): **RMSE** (menor mejor) / **F1 macro** (mayor mejor).
- `ml.elegir_ganador`: mejor modelo que **no** sea la referencia; `supera_referencia = mejora ≥ 5 %` (`MARGEN_BASELINE`). Si no, la app avisa.
- El ganador se reentrena con todo train y se evalúa **una sola vez** en test (`ml.metricas_test`):
  - regresión: RMSE, MAE, R², MAPE (si no hay ceros)
  - clasificación: F1 macro, accuracy, balanced accuracy, ROC-AUC (si hay `predict_proba`), informe por clase
- Gráfico: real vs predicción (regresión) o matriz de confusión.

## Red neuronal (`fases/red_neuronal.py`)

- Keras 3 con `KERAS_BACKEND="torch"` **forzado** (no `setdefault`): TensorFlow no está instalado. `torch.set_num_threads(≤4)`.
- MLP: Dense(ancho = clip(2·n_features, 16, 128), relu) → Dropout 0.2 → Dense(ancho/2, ≥8) → Dropout 0.2 → salida (1 lineal / softmax). AdamW(1e-3, wd 1e-4). Regresión: y estandarizada (tras la transformación opcional).
- Preprocesado: el mismo `ml.preprocesador` (familia distancia), clonado en cada `fit`.
- No entrena con <50 filas (`MIN_FILAS`). Pesos por clase `balanced` en clasificación. Lote = clip(n/50, 32, 512).
- **Early stopping revisado** (bloque D):
  1. Validación 20 % **barajada** y **estratificada** (antes `validation_split` cogía las últimas filas).
  2. `EarlyStopping(val_loss, patience=20, min_delta=1e-4, restore_best_weights, start_from_epoch=5)` + `ReduceLROnPlateau(factor 0.5, patience 7, min_lr 1e-5)`; máx. 300 épocas.
  3. **Reentreno con el 100 %** de los datos durante la mejor época encontrada.
- `evaluar_red` usa los **mismos folds** que los clásicos; guarda `mejor_epoca_por_fold`. Devuelve una red sin entrenar que `entrenamiento` ajusta si gana.
- Persistencia: `RedNeuronal.guardar` → `red_neuronal.keras` (**nunca .h5**) + `red_neuronal_prep.joblib` (preprocesado, clases, media/std de y, transformación). `RedNeuronal.cargar` lo restaura.

## Guardado (`app.py:ml_supervisado`)

1. `Auditoria.nuevo_entrenamiento(target)` reserva número → carpeta `experimentos/<id>/<NN>_<target>/` y tabla `predicciones_<id>_<NN>_<target>`.
2. `entrenamiento.guardar_modelo`: red → `.keras` + joblib; resto → `modelo.joblib` (pipeline completo, `compress=3`).
3. Predicciones de test (`indice, real, prediccion`) a SQLite.
4. Paso `ml/entrenamiento` en el JSON (tabla CV, ganador, métricas test, codificación, transformaciones, historia de la red, rutas).
