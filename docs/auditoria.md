# Auditoría y artefactos

Código: `core/auditoria.py`. Se ve en la app en la sección "Auditoría" (`app.py:ver_auditoria`).

## Un experimento = un JSON

Se crea en `app.py:cargar` con `Auditoria(nombre=tabla, origen={...})`. Id: `AAAAMMDD_HHMMSS_<6 hex>`. Ruta: `experimentos/<id>.json`.

```text
{
  id, nombre, creado,
  entorno: { python, sistema, librerias{pandas, numpy, ...}, git{commit, cambios_sin_commit},
             semillas{particion, ml, n_folds, test_size, umbral_nulos} },
  origen: { base_datos, tabla, importado_de? },     # importado_de: archivo o BD remota, sin credenciales
  entrenamientos_reservados: N,
  pasos: [ { n, fecha, fase, accion, detalle, datos?: {hash, filas, columnas{col: dtype}} } ]
}
```

| Método | Qué hace |
|---|---|
| `registrar(fase, accion, detalle, df=None)` | Añade un paso y escribe a disco **inmediatamente**. Con `df`, añade la huella |
| `huella(df)` | sha256 (16 hex) de `pd.util.hash_pandas_object(index=True)` + filas + dtypes. Mismo hash = mismos valores |
| `nuevo_entrenamiento(etiqueta)` | Reserva el siguiente número en el JSON (un fallo no provoca reutilización/sobrescritura) y devuelve carpeta + nombre de tabla de predicciones |
| `_guardar` | Escritura **atómica** (`.json.tmp` + `os.replace`) |
| `_a_json` | numpy → nativo, arrays completos, NaN/inf/NaT → `null`, fechas → ISO; `allow_nan=False` garantiza JSON válido |

## Pasos registrados

| fase / accion | Dónde | Detalle |
|---|---|---|
| preprocesamiento / carga | `app.py:cargar` | tabla (+ `fuente`) |
| preprocesamiento / particion | botón "Fijar objetivo y corte" | tipo, corte o semilla, estratificado, n_train/n_test, filas sin objetivo |
| preprocesamiento / outliers | "Aplicar a outliers" | método, límites, distribución, acción, índices eliminados (≤1000) |
| preprocesamiento / nulos | "Imputar nulos" | plan + valores de relleno + curvas del codo / fallback |
| preprocesamiento / guardado | `app.py:guardar` | tabla |
| ml / tipo_problema | antes de entrenar | sugerido y confirmado |
| ml / entrenamiento | supervisado | ver [fase3_ml.md](fase3_ml.md) |
| ml / forecasting | forecasting | serie, estacionalidad, comparativa, horizonte, rutas |
| ml / error | `app.py:fallo` | acción, tipo y mensaje de la excepción |

## Artefactos

- `experimentos/<id>/<NN>_<target>/`: modelos (ver [arquitectura.md](arquitectura.md#persistencia)).
- Tablas `predicciones_<id>_<NN>_<target>` en `data/datos.db`.
- Todo está ignorado por git (`experimentos/*.json`, `experimentos/*/`, `data/*.db`).

## Reglas

- Nunca guardar credenciales ni datos personales completos en el JSON (solo huellas y metadatos).
- Todo paso que cambie `ss.df` debe registrarse **con `df=`** para que quede la huella.
- Nuevas semillas/umbrales globales relevantes → añadirlos a `_semillas()`.
