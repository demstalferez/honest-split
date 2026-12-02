# Fase 1 · Preprocesamiento

UI: `app.py:fase_preprocesamiento`. Orden fijo en pantalla: carga → objetivo y corte → outliers → nulos → guardar.

## 1. Carga

- En `main`: selector de tabla de `data/datos.db` (excluye `datos_limpios` y `predicciones_*`) y `app.py:cargar`.
- Radio "Base local / Subir archivo / Base de datos remota" (ver [fuentes_de_datos.md](fuentes_de_datos.md)).
- `db.leer_tabla` aplica `db.convertir_tipos`: columnas de texto con ≥90 % de números → numéricas; con ≥90 % de fechas ISO **con guion** (`AAAA-MM[-DD][ hh:mm]`) → datetime; zonas horarias mezcladas → UTC sin zona. No convierte "2019" ni "20240101".

## 2. Objetivo y corte train/test (`fases/particion.py`)

Se fija **antes de reparar nada** y no se puede cambiar sin recargar.

| Elemento | Valor |
|---|---|
| Columna | `__particion` (`particion.COL_PARTICION`), valores `"train"` / `"test"` |
| Tamaño test | `particion.TEST_SIZE = 0.2` |
| Con columna de fecha | Temporal: test = filas con fecha > cuantil 80 % de las fechas con objetivo (`interpolation="lower"`, una fecha real) |
| Sin fecha | Aleatorio con `SEMILLA = 0`; estratificado si la sugerencia es clasificación y cada clase tiene ≥2 filas |
| Filas sin objetivo | Siempre a train (no evaluables, pero ayudan a reparar features) |

`particion.mascara_train(df)` devuelve la máscara; sin `__particion` todo cuenta como train (datos antiguos).

El objetivo no se ofrece si es una columna de fecha. `excluir = [target, "__particion"]` se pasa a toda la reparación: **el objetivo nunca se imputa ni se usa como feature**.

## 3. Outliers

Solo columnas numéricas **continuas** (`pre.apta_para_outliers`): no bool, no discretas (`pre.es_discreta`: enteras con ≤10 valores, p. ej. 0/1 o escalas 1-5), no constantes. Las descartadas se listan en pantalla.

| Paso | Función | Detalle |
|---|---|---|
| Distribución | `pre.comprobar_distribucion` | Shapiro sobre una muestra de 500 de train (con miles de datos Shapiro rechaza desviaciones irrelevantes). p > 0.05 → sugiere `zscore`; si no, `iqr`. <8 datos o constante → `iqr` |
| IQR | `pre.limites_outliers(..., "iqr", train)` | Q1 − 1.5·IQR, Q3 + 1.5·IQR (solo train). Aviso si IQR = 0 |
| Z-score robusto | `pre.limites_outliers(..., "zscore", train)` | mediana ± 3.5 · 1.4826·MAD (Iglewicz-Hoaglin). Si MAD = 0, desviación típica |
| Isolation Forest | `pre.detectar_outliers_isolation_forest` | Multivariante sobre todas las continuas salvo el objetivo; se ajusta en train y predice en todas; filas con nulos no se evalúan |

El usuario puede cambiar el método sugerido. Acciones (`pre.ACCIONES_OUTLIERS`, `pre.tratar_outliers`):

| Acción | Efecto |
|---|---|
| `recortar` | `clip` a los límites en train y test (no disponible con Isolation Forest) |
| `eliminar` | Borra filas outlier **solo de train** (borrar test sería elegir a mano con qué se evalúa) |
| `marcar` | Añade `<columna>_outlier` (o `iforest_outlier`) |
| `ignorar` | Nada (queda en la auditoría) |

Auditoría del paso: columnas evaluadas, distribución, método, límites, nº outliers (total y train), acción, índices eliminados (máx. 1000).

## 4. Nulos (`pre.plan_nulos` + `pre.imputar_nulos`)

Plan por columna (`UMBRAL_NULOS = 0.06`):

| Caso | Estrategia |
|---|---|
| Objetivo / `__particion` | No se imputa (las filas sin objetivo se descartan en la Fase 3) |
| Sin ningún valor en train | `descartar` la columna |
| Fecha | `no_imputar` (una fecha inventada no aporta) |
| < 6 %, numérica continua | `media` si \|skew\| < 0.5, si no `mediana` (calculada con train) |
| < 6 %, categórica o discreta | `moda` (de train) |
| ≥ 6 %, numérica continua | `knn_regresion` |
| ≥ 6 %, categórica o discreta | `knn_clasificacion` (voto de vecinos: no concentra todos los huecos en una categoría) |

Primero se aplican las simples y después los KNN, que así usan columnas ya reparadas.

### KNN (`pre.imputar_knn`)

- Se entrena con las filas **de train** que tienen el valor; predice los nulos de train y test.
- Categóricas: `pd.factorize` → entero → decodificar, conservando el tipo original (no mezcla `True` con `'True'`).
- Features (`pre._matriz_features`), todo ajustado con train y sin las columnas excluidas:
  - numéricas: mediana provisional + `StandardScaler`
  - categóricas ≤15 categorías: one-hot (`pd.get_dummies`)
  - categóricas >15: `TargetEncoder` respecto a la columna a imputar, con cross-fitting en las conocidas + escalado *(bloque D)*
  - tipo ID (≥90 % valores distintos): fuera
- **Fallback** a mediana/moda si no quedan features o hay < `MIN_CONOCIDOS_KNN = 50` valores conocidos en train.

### Regla del codo (`pre.elegir_k_codo`, `pre._punto_codo`)

1. Oculta un 20 % de los valores conocidos, prueba k = 1..20 (`K_MAX`) y mide el error: RMSE normalizado (numérica) o tasa de fallo (categórica).
2. Se repite con 3 cortes distintos (`REPETICIONES`) y se promedia (con uno solo k saltaba de 3 a 7 según la semilla).
3. Vecinos calculados una vez con k_max; submuestreo a 20 000 filas.
4. El codo = punto más alejado de la recta primero–último sobre el **mínimo acumulado** del error (si el error sube después, esos k no cuentan).
5. Curva casi plana (rango < `TOLERANCIA_CODO = 0.02`): menor k a esa distancia del mínimo.

La app dibuja la curva por columna con el k elegido.

## 5. Guardar

`app.py:guardar` → `db.guardar_tabla(ss.df)` en `datos_limpios` (reemplaza; nunca toca la tabla original). Pasa a EDA y ML. Mientras haya cambios sin guardar, la barra lateral avisa y la Fase 3 no deja entrenar.
