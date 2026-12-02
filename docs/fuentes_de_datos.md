# Fuentes de datos

## En `main`: SQLite local (`core/db.py`)

| Elemento | Valor |
|---|---|
| Base | `data/datos.db` (`db.RUTA_DB`), no versionada; se regenera con `python data/cargar_demo.py` (cada `data/*.csv` → tabla con el nombre del fichero, reemplazando) |
| Conexión | `db.conectar`: context manager que hace commit/rollback **y cierra** (evita "database is locked") |
| Nombres de tabla | Se validan contra `listar_tablas` y se citan con `db._citar` |
| Lectura | `db.leer_tabla` + `db.convertir_tipos` (texto numérico → número, fechas ISO con guion → datetime, zonas → UTC sin zona) |
| Escritura | `db.guardar_tabla(df, tabla)` reemplaza la tabla destino; nunca la de origen |
| Reservadas | `datos_limpios` (`TABLA_LIMPIA`), prefijo `predicciones_` (`PREFIJO_PREDICCIONES`) |

## Archivos y BD remotas (`core/fuentes.py`)

> Fusionado en `main` (`f717943`). Toca `app.py` (Fase 1), `core/fuentes.py` y `requirements.txt`. La conexión a un servidor PostgreSQL/MySQL real **no se ha probado** todavía (sí contra SQLite y puertos cerrados).

Principio: **todo lo externo se importa como copia** (tabla nueva en la SQLite local) y el pipeline sigue igual desde esa tabla. Las BD remotas **solo se leen**.

### UI (`app.py`)

Radio `w_fuente` con tres opciones: `carga_base_local`, `carga_archivo`, `carga_bd_remota`. Tras importar, `importar_y_cargar` → `pedir_carga` (con confirmación si hay trabajo en curso; `confirmar_carga_pendiente`) → `cargar(tabla, origen)`, que guarda `origen` en la auditoría bajo `origen.importado_de`.

`elegir_nombre_tabla`: nombre saneado; si ya existe, ofrece "crear `nombre_2`" o "reemplazar" (no ofrece reemplazar la tabla del experimento en curso).

### Archivos

| Formato | Extensiones | Lector |
|---|---|---|
| Texto delimitado | `.csv .tsv .txt .tab` | separador auto (`csv.Sniffer` + recuento) o elegido; codificación auto `utf-8(-sig) → cp1252 → latin-1`; con `;` se asume coma decimal |
| Excel | `.xlsx .xlsm` (openpyxl), `.xls` (xlrd) | selector de hoja |
| Parquet | `.parquet .pq` | `pd.read_parquet` |
| JSON | `.json .jsonl .ndjson` | lista de registros (`json_normalize`, anidados → `a.b`), JSON Lines, `{"clave": [...]}` o orient columns |

- Máx. 200 MB; se quitan filas/columnas totalmente vacías; error claro (`ErrorFuente`) si no hay datos.
- `fuentes.preparar_para_sqlite`: nombres de columna únicos (sin distinguir mayúsculas), Decimal → float, fechas sueltas → ISO, listas/dicts → JSON, bytes → hex, tz → UTC.
- Nombre de tabla: `fuentes.sanear_nombre` (ASCII minúsculas, prefijo por tipo: `csv_`, `xlsx_`...; evita `datos_limpios`, `predicciones_*`, `sqlite_*`).
- Auditoría (`fuentes.origen_archivo`): nombre, **sha256**, bytes, separador/codificación/hoja, tabla local, filas, columnas.
- Lecturas cacheadas en sesión por `file_id` (`app.py:_cache_sesion`).

### BD remotas

| Motor | Driver SQLAlchemy | Puerto | Prefijo tabla |
|---|---|---|---|
| PostgreSQL | `postgresql+psycopg` | 5432 | `pg_` |
| MySQL / MariaDB | `mysql+pymysql` | 3306 | `mysql_` |

Flujo: formulario (host, puerto, base, esquema opcional, usuario, contraseña, SSL) → "Conectar y listar tablas" (tablas y vistas) → vista previa (20 filas) → límite de filas (por defecto 100 000; 0 = todas; sin orden garantizado) → importar.

Seguridad:
- `fuentes.Conexion` (dataclass frozen): contraseña con `repr=False`; `describir()` sin usuario ni contraseña.
- Engine con `NullPool` (no quedan conexiones vivas), `hide_parameters=True`, timeout 10 s.
- Transacción `READ ONLY` en cada conexión + rollback al salir (`_conexion_lectura`).
- `fuentes.mensaje_error` clasifica el error (credenciales, timeout, host, permisos, SSL...) y `ocultar_secretos` borra la contraseña (en claro y URL-codificada) del texto.
- Credenciales **solo en memoria** (campo del formulario sin clave `w_`); nunca en disco ni en la auditoría. Valores por defecto opcionales desde `.streamlit/secrets.toml` sección `[bd_remota]` (ignorado por git).
- SSL MySQL = cifrado sin verificar certificado (equivalente a `sslmode=require`).
- Auditoría (`fuentes.origen_remoto`): motor, host, puerto, base, esquema, ssl, tabla remota, límite, `posiblemente_truncada`.

Dependencias añadidas: `sqlalchemy>=2.0,<3`, `psycopg[binary]>=3.1`, `pymysql>=1.1`, `openpyxl>=3.1`, `xlrd>=2.0`.
