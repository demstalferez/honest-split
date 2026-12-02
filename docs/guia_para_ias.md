# Guía para IAs (y personas) que modifiquen el código

Lee antes [arquitectura.md](arquitectura.md) y [decisiones.md](decisiones.md).

## Invariantes (no romper)

| # | Invariante | Dónde se garantiza |
|---|---|---|
| 1 | **Sin fuga**: nada que se ajuste ve filas de test. Estadísticos, límites, KNN, codificadores, escaladores y transformaciones se ajustan con `particion.mascara_train(df)` o dentro del `Pipeline` de cada fold | `fases/preprocesamiento.py`, `ml.preprocesador` |
| 2 | El objetivo nunca se imputa ni es feature; `<target>_outlier` tampoco es feature | `excluir` en `app.py`, `ml.preparar_xy` |
| 3 | "eliminar" solo quita filas de train; el test no se toca | `pre.tratar_outliers` |
| 4 | La Fase 3 respeta `__particion` y evalúa el ganador **una vez** en test | `ml.separar`, `entrenamiento.entrenar_supervisado` |
| 5 | La referencia (dummy/naive) nunca gana | `ml.elegir_ganador`, `fc.evaluar` |
| 6 | Keras en `.keras`, nunca `.h5`; `KERAS_BACKEND="torch"` forzado antes de importar keras | `red_neuronal.py` |
| 7 | Credenciales solo en memoria; nunca en disco, auditoría, logs ni mensajes de error | `core/fuentes.py` |
| 8 | BD remotas solo lectura | `fuentes._conexion_lectura` |
| 9 | `ss.df` solo cambia vía `cambiar_datos()`, y el paso se registra en la auditoría con `df=` | `app.py` |
| 10 | Un resultado de ML solo se muestra si su `clave` coincide con `clave_resultado(...)` actual; si añades un parámetro que cambia el resultado, inclúyelo en la clave | `app.py` |
| 11 | Pins de `requirements.txt` (numpy<2, pandas<3, torch<2.6, pyarrow<24); Python 3.12 | ver D14 |
| 12 | Nunca modificar la tabla de origen; resultados a `datos_limpios` / `predicciones_*` | `db.guardar_tabla` |
| 13 | JSON de auditoría válido: pasar valores raros por `_a_json`; no `default=str` | `core/auditoria.py` |
| 14 | Un modelo que falla no tumba a los demás (se muestra con su error) | `ml.evaluar_clasicos`, `fc.evaluar`, `evaluar_red` |

## Convenciones

- Todo en **español**: nombres, UI, comentarios, mensajes de commit.
- Comentarios que explican **el porqué** (a menudo "antes pasaba X"), no el qué.
- Constantes en MAYÚSCULAS al inicio del módulo (umbrales, semillas). Semilla 0 en todo.
- Lógica en `fases/` y `core/` sin Streamlit (testeable); `app.py` solo UI y estado.
- Widgets cuyo valor debe sobrevivir al cambio de fase: `key="w_..."`. No uses `w_` en `file_uploader` ni en la contraseña.
- Imports pesados (keras, torch, statsmodels, neuralprophet, sqlalchemy) perezosos.
- Errores para el usuario: `st.error` + `app.py:fallo` (lo audita), nunca traza sin capturar.

## Recetas

### Añadir un modelo supervisado
1. `fases/ml.py:modelos_clasicos`: añádelo al dict de regresión y/o clasificación.
2. Si es de árbol, añade su nombre a `ml.FAMILIA_ARBOL` (decide ordinal vs target encoding y si se transforman features).
3. Si escala mal, condiciónalo al nº de filas como `MAX_FILAS_SVM`.
4. Debe ser clonable por sklearn y serializable con joblib. Si no lo es (como la red), crea una clase con `fit/predict/predict_proba/classes_` y su propio `guardar`, y trátala en `entrenamiento.guardar_modelo`.

### Añadir un modelo de forecasting
`fc.evaluar`: nueva función `con_x()` que devuelva `(pred_test, params)` y `probar("Nombre", con_x)`; soporte en `fc.reentrenar_y_predecir` y `fc.guardar_modelo`. No empieces el nombre por "Naive" (se tomaría como referencia).

### Añadir una transformación
`fases/transformaciones.py`: constante del método, regla en `sugerir`, rama en `transformador`, `envolver_objetivo`, `aplicar_y`, `invertir_y`. Ajuste solo con train; inversa obligatoria para el objetivo.

### Añadir una estrategia de imputación / acción de outliers
`pre.plan_nulos` + `pre.imputar_nulos` (guardar en `detalle` lo necesario para la auditoría) / `pre.ACCIONES_OUTLIERS` + `pre.tratar_outliers`. Respetar `train`.

### Añadir una fuente de datos
En `core/fuentes.py`: lector que devuelva `DataFrame` + `info`, función `origen_*` sin secretos; en `app.py` una función `carga_*` añadida a `FUENTES` que termine en `importar_y_cargar`. Nuevas dependencias con pin compatible con numpy<2.

## Cómo probar

No hay suite de tests en el repo: se prueba con scripts sueltos y con `streamlit.testing.v1.AppTest`.

```bash
.venv/bin/python data/cargar_demo.py
.venv/bin/python -c "
from streamlit.testing.v1 import AppTest
at = AppTest.from_file('app.py', default_timeout=600).run()
assert not at.exception
at.button[0].click().run()        # Cargar datos (tabla por defecto)
print([e.value for e in at.error])
"
```

Casos mínimos tras un cambio:
- `clientes`: objetivo `gasto` (regresión) y `abandona` (clasificación), con nulos en `region`; outliers con cada acción.
- `ventas_mensuales`: objetivo `ventas`, corte temporal por `mes`, forecasting.
- Comprobar que el JSON en `experimentos/` es válido (`json.load`) y sin credenciales.

**Limpieza después de probar** (no dejar basura):

```bash
rm -rf experimentos/2* lightning_logs
.venv/bin/python - <<'EOF'
import sqlite3
con = sqlite3.connect("data/datos.db")
for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
    if t.startswith(("predicciones_", "zz_")) or t == "datos_limpios":
        con.execute(f'DROP TABLE "{t}"')
con.commit(); con.close()
EOF
```

(`zz_*` es el prefijo convenido para tablas temporales de prueba.)

## Antes de hacer commit
- Probado con los dos datasets demo.
- Un commit por bloque en `main`, mensaje en español con lista de cambios y su porqué.
- Sin `.env`, `secrets.toml`, `data/*.db` ni `experimentos/*`.
