# Arquitectura

## Módulos

| Ruta | Responsabilidad | Depende de |
|---|---|---|
| `app.py` | Toda la UI Streamlit y el estado de sesión. Orquesta las fases; no contiene lógica estadística | `core.*`, `fases.*` |
| `core/db.py` | SQLite local `data/datos.db`: conectar (se cierra siempre), listar, leer (+ conversión de tipos), guardar | pandas, sqlite3 |
| `core/auditoria.py` | Clase `Auditoria`: JSON del experimento, huella de datos, entorno, carpeta de artefactos | `fases.ml/particion/preprocesamiento` (import local para semillas) |
| `core/fuentes.py` | Archivos y BD remotas → importación a la SQLite local | `core.db`, sqlalchemy, drivers |
| `fases/particion.py` | Columna `__particion` (train/test) | sklearn |
| `fases/preprocesamiento.py` | Distribución, outliers, plan e imputación de nulos | `fases.codificacion` |
| `fases/codificacion.py` *(bloque D)* | Regla de codificación de categóricas por cardinalidad y familia de modelo | sklearn |
| `fases/transformaciones.py` *(bloque D)* | Sugerencia y aplicación de log1p / Yeo-Johnson | sklearn |
| `fases/eda.py` | Tipos de variable y gráficos Plotly | plotly |
| `fases/ml.py` | Tipo de problema, preparación X/y, preprocesador, batería de modelos, CV, métricas, ganador | `codificacion`, `transformaciones`, `particion` |
| `fases/red_neuronal.py` | `RedNeuronal` (MLP Keras 3 / torch) con interfaz fit/predict | `ml`, `transformaciones`, keras, torch |
| `fases/entrenamiento.py` | Orquesta supervisado (clásicos + red), elige y guarda el ganador | `ml`, `red_neuronal` |
| `fases/forecasting.py` | Serie regular, estacionalidad, ARIMA/SARIMA, NeuralProphet, naive | statsmodels, pmdarima, neuralprophet |
| `data/cargar_demo.py` | Regenera `data/datos.db` desde `data/*.csv` | pandas |

Imports perezosos (para que la app arranque rápido): `fases.entrenamiento` (Keras/PyTorch) se importa al pulsar "Entrenar" en `app.py:ml_supervisado`; `fases.forecasting` dentro de `app.py:ml_forecasting`; `neuralprophet` dentro de `forecasting.py:ajustar_neuralprophet`; sqlalchemy dentro de las funciones de `core/fuentes.py`.

## Flujo de datos

```mermaid
flowchart LR
    subgraph Fuentes
      CSV[data/*.csv] -->|cargar_demo.py| DB[(data/datos.db)]
      ARCH[Archivo subido] -->|fuentes.importar| DB
      REM[(PostgreSQL / MySQL<br/>solo lectura)] -->|fuentes.importar| DB
    end
    DB -->|db.leer_tabla + convertir_tipos| DF[ss.df]
    DF --> P[Fijar objetivo + __particion]
    P --> O[Outliers<br/>límites con train]
    O --> N[Nulos<br/>relleno/KNN con train]
    N -->|guardar| LIMPIA[(datos_limpios)]
    LIMPIA -.mismo ss.df.-> EDA[Fase 2 EDA]
    LIMPIA -.mismo ss.df.-> ML[Fase 3]
    ML --> SUP[Supervisado<br/>CV 5 + test Fase 1]
    ML --> FC[Forecasting<br/>último 20 % de la serie]
    SUP --> ART[experimentos/ID/NN_target/]
    FC --> ART
    SUP --> PRED[(predicciones_ID_NN_target)]
    FC --> PRED
    P & O & N & SUP & FC --> JSON[experimentos/ID.json]
```

Notas:
- EDA y ML leen `ss.df` en memoria, no releen `datos_limpios`. La Fase 3 **exige** que `ss.df` esté guardado (`app.py:aviso_sin_guardar(bloquear=True)`) para que lo entrenado coincida con lo guardado.
- La columna `__particion` viaja con los datos (también se guarda en `datos_limpios`). EDA la quita al mostrar; `ml.preparar_xy` la quita de X.

## Estado de sesión (`st.session_state`, alias `ss`)

| Clave | Qué guarda | Dónde se escribe |
|---|---|---|
| `df` | Datos activos | **solo** `app.py:cambiar_datos` |
| `version` | Contador que sube en cada cambio de datos | `cambiar_datos` |
| `sin_guardar` / `guardado` | Si `ss.df` difiere de `datos_limpios` | `cambiar_datos`, `guardar` |
| `tabla` | Tabla de origen | `cargar` |
| `auditoria` | Objeto `Auditoria` del experimento | `cargar` |
| `config` | `{"target", "col_fecha"}` fijados en la Fase 1 | botón "Fijar objetivo y corte" |
| `codos` | Detalle de la imputación (curvas del codo / fallback) | botón "Imputar nulos" |
| `res_sup` / `res_fc` | Último resultado supervisado / forecasting, con su `clave` | Fase 3 |
| `confirmar_carga` (+ `carga_pendiente`) | Confirmación al recargar con trabajo en curso | `cargar` / `pedir_carga` |
| `w_*` | Valores de widgets | widgets con `key="w_..."` |
| `bd_tablas`, `bd_previa`, `_hojas_archivo`, `_lectura_archivo` | Cachés de la UI de carga | `app.py:carga_bd_remota`, `_cache_sesion` |

Mecanismos clave:

1. **Widgets `w_*`**: Streamlit borra el estado de los widgets no pintados (al cambiar de fase). Al inicio de cada ejecución `app.py` hace `ss[k] = ss[k]` para toda clave que empieza por `w_`, y así se conservan. `app.py:opciones_validas` olvida un valor recordado que ya no está entre las opciones (otra tabla, otras columnas).
2. **Versión de datos**: `cambiar_datos(nuevo)` es el único punto donde cambia `ss.df`; sube `version` y marca `sin_guardar`.
3. **`clave_resultado(**extra)`** = `(id de experimento, version, parámetros ordenados)`. Cada resultado de ML guarda su `clave`; si no coincide con la actual (otros datos, otro objetivo, otro horizonte, otras transformaciones...) **no se muestra**. Evita enseñar métricas de datos anteriores.
4. **Nuevo experimento**: `app.py:cargar` borra `config, codos, res_sup, res_fc, confirmar_carga, guardado` y crea otra `Auditoria`. Si ya había pasos (>1), el primer clic solo pide confirmación.

## Persistencia

| Qué | Dónde | En git |
|---|---|---|
| Datos de origen e importados | `data/datos.db` (tablas) | No (`data/*.db`) |
| Resultado Fase 1 | tabla `datos_limpios` (se reemplaza cada vez) | No |
| Predicciones | tablas `predicciones_<id>_<NN>_<target>` | No |
| Auditoría | `experimentos/<id>.json` | No |
| Modelos | `experimentos/<id>/<NN>_<target>/` (`modelo.joblib`, `red_neuronal.keras` + `red_neuronal_prep.joblib`, `arima.joblib`/`sarima.joblib`, `neuralprophet.np`) | No |
