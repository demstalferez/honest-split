"""Fuentes de datos externas: archivos subidos y bases de datos remotas (PostgreSQL, MySQL/MariaDB).

Todo lo que se carga se IMPORTA como tabla nueva en la SQLite local (core/db.py) y el pipeline sigue
desde esa tabla. Las bases remotas solo se leen.

Seguridad de credenciales: la contraseña vive únicamente en `Conexion` (que no la muestra en su repr)
y en el engine. Nunca se devuelve en `describir()`, ni en el origen de la auditoría, ni en los mensajes
de error: `mensaje_error` la borra del texto de cualquier excepción antes de enseñarlo.

Sin Streamlit: funciones puras y testeables.
"""
from __future__ import annotations

import csv
import datetime as dt
import decimal
import hashlib
import io
import json
import re
import ssl
import unicodedata
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from urllib.parse import quote, quote_plus

import numpy as np
import pandas as pd

from core import db

TAMANO_MAXIMO_MB = 200          # igual que el límite por defecto de subida de Streamlit
TIMEOUT_CONEXION_S = 10
FILAS_VISTA_PREVIA = 20
LONGITUD_MAXIMA_NOMBRE = 60
SEPARADORES = [",", ";", "\t", "|"]
CODIFICACIONES = ["utf-8", "cp1252", "latin-1"]   # latin-1 decodifica cualquier byte: siempre es el último

# Extensión → tipo de lector y prefijo de la tabla importada
TIPOS_ARCHIVO = {
    ".csv": "csv", ".tsv": "csv", ".txt": "csv", ".tab": "csv",
    ".xlsx": "xlsx", ".xlsm": "xlsx", ".xls": "xls",
    ".parquet": "parquet", ".pq": "parquet",
    ".json": "json", ".jsonl": "json", ".ndjson": "json",
}
EXTENSIONES = sorted(e.lstrip(".") for e in TIPOS_ARCHIVO)

MOTORES = {
    "postgresql": {"nombre": "PostgreSQL", "driver": "postgresql+psycopg", "puerto": 5432, "prefijo": "pg"},
    "mysql": {"nombre": "MySQL / MariaDB", "driver": "mysql+pymysql", "puerto": 3306, "prefijo": "mysql"},
}


class ErrorFuente(Exception):
    """Error con un mensaje apto para el usuario (sin credenciales ni trazas)."""


# ---------------------------------------------------------------- nombres de tabla

def sanear_nombre(texto: str, prefijo: str = "") -> str:
    """Identificador seguro para SQLite: minúsculas ASCII, dígitos y '_' (sin acentos ni espacios).

    `sanear_nombre("Ventas 2024 (copia).csv" sin extensión, "csv")` → "csv_ventas_2024_copia"."""
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    texto = re.sub(r"[^a-z0-9]+", "_", texto.lower()).strip("_")
    partes = [p for p in (prefijo, texto) if p]
    nombre = "_".join(partes) or "tabla"
    if nombre[0].isdigit():
        nombre = "t_" + nombre
    nombre = nombre[:LONGITUD_MAXIMA_NOMBRE].rstrip("_")
    if nombre == db.TABLA_LIMPIA or nombre.startswith(db.PREFIJO_PREDICCIONES) or nombre.startswith("sqlite_"):
        nombre = "importada_" + nombre  # nombres reservados por la app o por SQLite
    return nombre[:LONGITUD_MAXIMA_NOMBRE]


def nombre_libre(nombre: str, existentes) -> str:
    """El propio nombre si no existe; si no, nombre_2, nombre_3... (sin distinguir mayúsculas,
    como hace SQLite con los nombres de tabla)."""
    usados = {t.lower() for t in existentes}
    if nombre.lower() not in usados:
        return nombre
    n = 2
    while f"{nombre}_{n}".lower() in usados:
        n += 1
    return f"{nombre}_{n}"


def nombre_sugerido_archivo(nombre_archivo: str, hoja: str | None = None) -> str:
    tipo = tipo_archivo(nombre_archivo)
    base = PurePath(nombre_archivo).stem
    return sanear_nombre(f"{base}_{hoja}" if hoja else base, prefijo=tipo)


def nombre_sugerido_remoto(motor: str, tabla: str) -> str:
    return sanear_nombre(tabla, prefijo=MOTORES[motor]["prefijo"])


# ---------------------------------------------------------------- archivos

def tipo_archivo(nombre_archivo: str) -> str:
    ext = PurePath(nombre_archivo).suffix.lower()
    if ext not in TIPOS_ARCHIVO:
        raise ErrorFuente(f"Formato no admitido ('{ext or 'sin extensión'}'). "
                          f"Usa: {', '.join(EXTENSIONES)}.")
    return TIPOS_ARCHIVO[ext]


def sha256(contenido: bytes) -> str:
    return hashlib.sha256(contenido).hexdigest()


def comprobar_tamano(contenido: bytes, maximo_mb: float = TAMANO_MAXIMO_MB) -> None:
    if not contenido:
        raise ErrorFuente("El archivo está vacío.")
    mb = len(contenido) / 1024 ** 2
    if mb > maximo_mb:
        raise ErrorFuente(f"El archivo ocupa {mb:.1f} MB y el máximo es {maximo_mb:g} MB. "
                          "Para tablas tan grandes es mejor importarlas desde una base de datos.")


def decodificar(contenido: bytes, codificacion: str | None = None) -> tuple[str, str]:
    """Texto y codificación usada. Sin codificación, prueba utf-8 (con o sin BOM), cp1252 y latin-1."""
    if codificacion:
        try:
            return contenido.decode(codificacion), codificacion
        except (UnicodeDecodeError, LookupError) as e:
            raise ErrorFuente(f"El archivo no se puede leer como {codificacion}: {e}") from None
    for cod in CODIFICACIONES:
        try:
            texto = contenido.decode("utf-8-sig" if cod == "utf-8" else cod)
            return texto, cod
        except UnicodeDecodeError:
            continue
    raise ErrorFuente("No se reconoce la codificación del archivo.")  # inalcanzable: latin-1 lee todo


def detectar_separador(texto: str) -> str:
    """Separador más probable entre , ; tabulador y |. Usa csv.Sniffer y, si duda, el carácter que
    aparece el mismo número de veces (y al menos una) en más líneas."""
    lineas = [l for l in texto.splitlines()[:50] if l.strip()]
    if not lineas:
        raise ErrorFuente("El archivo no tiene datos.")
    muestra = "\n".join(lineas)
    try:
        sep = csv.Sniffer().sniff(muestra, delimiters="".join(SEPARADORES)).delimiter
        if sep in SEPARADORES:
            return sep
    except csv.Error:
        pass
    mejor, puntuacion = ",", (0.0, 0)
    for sep in SEPARADORES:
        cuentas = [l.count(sep) for l in lineas]
        moda, veces = Counter(cuentas).most_common(1)[0]
        if moda == 0:
            continue
        p = (veces / len(cuentas), moda)
        if p > puntuacion:
            mejor, puntuacion = sep, p
    return mejor


def hojas_excel(nombre_archivo: str, contenido: bytes) -> list[str]:
    tipo = tipo_archivo(nombre_archivo)
    if tipo not in ("xlsx", "xls"):
        return []
    comprobar_tamano(contenido)
    try:
        with pd.ExcelFile(io.BytesIO(contenido), engine=_motor_excel(tipo)) as libro:
            return [str(h) for h in libro.sheet_names]
    except Exception as e:
        raise ErrorFuente(f"No se puede abrir el Excel: {_resumen(e)}") from None


def leer_archivo(nombre_archivo: str, contenido: bytes, hoja: str | None = None,
                 separador: str | None = None, codificacion: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Lee un archivo subido. Devuelve (datos, info) con lo detectado: tipo, separador, codificación, hoja.

    Lanza ErrorFuente con un mensaje claro si está vacío, es demasiado grande o no se puede leer."""
    tipo = tipo_archivo(nombre_archivo)
    comprobar_tamano(contenido)
    info = {"tipo": tipo}
    try:
        if tipo == "csv":
            df = _leer_texto_delimitado(contenido, separador, codificacion, info)
        elif tipo in ("xlsx", "xls"):
            hojas = hojas_excel(nombre_archivo, contenido)
            hoja = hoja if hoja is not None else (hojas[0] if hojas else None)
            if hoja not in hojas:
                raise ErrorFuente(f"La hoja '{hoja}' no existe. Hojas: {', '.join(hojas)}.")
            df = pd.read_excel(io.BytesIO(contenido), sheet_name=hoja, engine=_motor_excel(tipo))
            info["hoja"] = hoja
        elif tipo == "parquet":
            df = pd.read_parquet(io.BytesIO(contenido))
        else:
            df = _leer_json(contenido, codificacion, info)
    except ErrorFuente:
        raise
    except Exception as e:
        raise ErrorFuente(f"No se puede leer '{nombre_archivo}' como {tipo.upper()}: {_resumen(e)}") from None
    df = df.dropna(how="all").dropna(axis=1, how="all")   # filas/columnas totalmente vacías (típico en Excel)
    if df.empty or df.shape[1] == 0:
        raise ErrorFuente(f"'{nombre_archivo}' no contiene datos tabulares.")
    return df.reset_index(drop=True), info


def _motor_excel(tipo: str) -> str:
    return "openpyxl" if tipo == "xlsx" else "xlrd"


def _leer_texto_delimitado(contenido: bytes, separador, codificacion, info: dict) -> pd.DataFrame:
    texto, cod = decodificar(contenido, codificacion)
    sep = separador or detectar_separador(texto)
    # Con ';' lo habitual (Excel en español) es la coma decimal. Si una columna usa punto, queda como
    # texto y convertir_tipos la pasa a número al cargarla desde SQLite.
    decimal_ = "," if sep == ";" else "."
    info.update(codificacion=cod, separador=sep, decimal=decimal_)
    try:
        return pd.read_csv(io.StringIO(texto), sep=sep, decimal=decimal_, engine="python")
    except pd.errors.EmptyDataError:
        raise ErrorFuente("El archivo no tiene datos.") from None


def _leer_json(contenido: bytes, codificacion, info: dict) -> pd.DataFrame:
    texto, cod = decodificar(contenido, codificacion)
    info["codificacion"] = cod
    try:
        datos = json.loads(texto)
    except json.JSONDecodeError:
        # JSON Lines: un objeto por línea
        try:
            datos = [json.loads(l) for l in texto.splitlines() if l.strip()]
        except json.JSONDecodeError as e:
            raise ErrorFuente(f"JSON no válido (línea {e.lineno}, columna {e.colno}).") from None
        info["formato_json"] = "lineas"
    if isinstance(datos, dict):
        listas = [k for k, v in datos.items() if isinstance(v, list)]
        if len(listas) == 1:                      # {"datos": [...], "meta": ...}
            info["clave_json"] = listas[0]
            datos = datos[listas[0]]
        elif datos and all(isinstance(v, dict) for v in datos.values()):
            return pd.DataFrame(datos)            # {"col": {"0": v, ...}}: orient="columns" de pandas
        else:
            return pd.DataFrame(datos) if listas else pd.DataFrame([datos])
    if not isinstance(datos, list) or not datos:
        raise ErrorFuente("El JSON no contiene una lista de registros.")
    if all(isinstance(r, dict) for r in datos):
        return pd.json_normalize(datos, sep=".")  # objetos anidados → columnas a.b
    return pd.DataFrame(datos)


# ---------------------------------------------------------------- importar a la SQLite local

def preparar_para_sqlite(df: pd.DataFrame) -> pd.DataFrame:
    """Adapta los datos para que SQLite los acepte sin errores:
    - nombres de columna de texto, no vacíos y únicos (SQLite no distingue mayúsculas);
    - Decimal → float, fechas/horas sueltas → texto ISO, listas/dicts → JSON, bytes/UUID/otros → texto;
    - fechas con zona horaria → UTC sin zona."""
    df = df.copy()
    nombres, usados = [], set()
    for i, c in enumerate(df.columns):
        base = str(c).strip() if c is not None and str(c).strip() else f"columna_{i + 1}"
        nombre, n = base, 2
        while nombre.lower() in usados:
            nombre, n = f"{base}_{n}", n + 1
        usados.add(nombre.lower())
        nombres.append(nombre)
    df.columns = nombres
    for col in df.columns:
        serie = df[col]
        if isinstance(serie.dtype, pd.DatetimeTZDtype):
            df[col] = serie.dt.tz_convert("UTC").dt.tz_localize(None)
        elif serie.dtype == object:
            df[col] = serie.map(_valor_sqlite)
        elif not (pd.api.types.is_numeric_dtype(serie) or pd.api.types.is_bool_dtype(serie)
                  or pd.api.types.is_datetime64_any_dtype(serie) or pd.api.types.is_string_dtype(serie)):
            df[col] = serie.astype(object).map(_valor_sqlite)   # categóricas, intervalos, duraciones...
    return df


def _valor_sqlite(v):
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (pd.Timestamp, dt.datetime)):
        if v.tzinfo is not None:
            v = pd.Timestamp(v).tz_convert("UTC").tz_localize(None)
        return v.isoformat(sep=" ")
    if isinstance(v, (dt.date, dt.time)):
        return v.isoformat()
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False, default=str)
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v).hex()
    if isinstance(v, np.ndarray):
        return json.dumps(v.tolist(), ensure_ascii=False, default=str)
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)  # UUID, Interval, timedelta, etc.


def importar(df: pd.DataFrame, tabla: str, reemplazar: bool = False, ruta: Path = db.RUTA_DB) -> dict:
    """Escribe `df` como tabla `tabla` en la SQLite local. No sobrescribe salvo `reemplazar=True`.
    Devuelve filas y columnas importadas."""
    if tabla != sanear_nombre(tabla):
        raise ErrorFuente(f"Nombre de tabla no válido: '{tabla}'. Sugerido: '{sanear_nombre(tabla)}'.")
    existentes = db.listar_tablas(ruta) if Path(ruta).exists() else []
    if tabla.lower() in {t.lower() for t in existentes} and not reemplazar:
        raise ErrorFuente(f"La tabla '{tabla}' ya existe en la base local.")
    datos = preparar_para_sqlite(df)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    try:
        with db.conectar(ruta) as con:
            datos.to_sql(tabla, con, if_exists="replace", index=False, chunksize=10_000)
    except Exception as e:
        raise ErrorFuente(f"No se pudo guardar en la base local: {_resumen(e)}") from None
    return {"tabla_local": tabla, "filas": len(datos), "columnas": list(datos.columns),
            "reemplazada": tabla.lower() in {t.lower() for t in existentes}}


def origen_archivo(nombre_archivo: str, contenido: bytes, info: dict, resultado: dict) -> dict:
    """Trazabilidad de un archivo importado (para la auditoría)."""
    return {"tipo_fuente": "archivo", "archivo": PurePath(nombre_archivo).name,
            "sha256": sha256(contenido), "bytes": len(contenido), **info,
            "tabla_local": resultado["tabla_local"], "filas": resultado["filas"],
            "n_columnas": len(resultado["columnas"]), "columnas": resultado["columnas"]}


# ---------------------------------------------------------------- bases de datos remotas

@dataclass(frozen=True)
class Conexion:
    """Parámetros de conexión. La contraseña no sale en repr() ni en describir()."""
    motor: str
    host: str
    puerto: int
    base_datos: str
    usuario: str
    contrasena: str = field(default="", repr=False)
    esquema: str | None = None
    ssl: bool = False

    def __post_init__(self):
        if self.motor not in MOTORES:
            raise ErrorFuente(f"Motor no admitido: {self.motor}. Opciones: {', '.join(MOTORES)}.")
        faltan = [n for n, v in (("host", self.host), ("base de datos", self.base_datos),
                                 ("usuario", self.usuario)) if not str(v or "").strip()]
        if faltan:
            raise ErrorFuente(f"Falta: {', '.join(faltan)}.")
        if not 0 < int(self.puerto) < 65536:
            raise ErrorFuente(f"Puerto no válido: {self.puerto}.")

    def describir(self) -> dict:
        """Lo que se puede guardar en la auditoría: sin usuario ni contraseña."""
        return {"motor": self.motor, "host": self.host.strip(), "puerto": int(self.puerto),
                "base_datos": self.base_datos.strip(), "esquema": self.esquema or None, "ssl": self.ssl}


def crear_url(cfg: Conexion):
    from sqlalchemy import URL
    query = {"sslmode": "require"} if cfg.motor == "postgresql" and cfg.ssl else {}
    if cfg.motor == "mysql":
        query["charset"] = "utf8mb4"
    return URL.create(MOTORES[cfg.motor]["driver"], username=cfg.usuario.strip(),
                      password=cfg.contrasena or None, host=cfg.host.strip(), port=int(cfg.puerto),
                      database=cfg.base_datos.strip(), query=query)


def crear_engine(cfg: Conexion):
    """Engine de solo lectura en intención (la app solo hace SELECT), sin pool: cada operación abre
    y cierra su conexión, así no quedan conexiones (ni credenciales) vivas entre ejecuciones."""
    from sqlalchemy import create_engine
    from sqlalchemy.pool import NullPool
    if cfg.motor == "postgresql":
        args = {"connect_timeout": TIMEOUT_CONEXION_S, "application_name": "pipeline_streamlit"}
    else:
        args = {"connect_timeout": TIMEOUT_CONEXION_S}
        if cfg.ssl:  # equivalente a sslmode=require: cifrado obligatorio sin verificar el certificado
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            args["ssl"] = ctx
    return create_engine(crear_url(cfg), poolclass=NullPool, connect_args=args,
                         hide_parameters=True)


@contextmanager
def _conexion_lectura(cfg: Conexion):
    """Conexión con errores saneados y transacción de solo lectura (defensa extra: la app solo lee)."""
    engine = crear_engine(cfg)
    try:
        with engine.connect() as con:
            if con.dialect.name == "postgresql":
                con.exec_driver_sql("SET TRANSACTION READ ONLY")
            elif con.dialect.name in ("mysql", "mariadb"):
                con.exec_driver_sql("SET SESSION TRANSACTION READ ONLY")
            yield con
            con.rollback()
    except ErrorFuente:
        raise
    except Exception as e:
        raise ErrorFuente(mensaje_error(e, cfg)) from None
    finally:
        engine.dispose()


def probar_conexion(cfg: Conexion) -> str:
    """Conecta y devuelve la versión del servidor."""
    with _conexion_lectura(cfg) as con:
        return str(con.exec_driver_sql("SELECT version()").scalar())


def listar_tablas_remotas(cfg: Conexion) -> list[dict]:
    """Tablas y vistas del esquema (o de la base, en MySQL) ordenadas por nombre."""
    from sqlalchemy import inspect
    with _conexion_lectura(cfg) as con:
        ins = inspect(con)
        esquema = cfg.esquema or None
        tablas = [{"nombre": t, "tipo": "tabla"} for t in ins.get_table_names(schema=esquema)]
        vistas = [{"nombre": v, "tipo": "vista"} for v in ins.get_view_names(schema=esquema)]
    return sorted(tablas + vistas, key=lambda d: d["nombre"].lower())


def _consulta(cfg: Conexion, tabla: str, limite: int | None):
    """SELECT * FROM esquema.tabla [LIMIT n], con identificadores citados por el dialecto."""
    from sqlalchemy import literal_column, select, table
    consulta = select(literal_column("*")).select_from(table(tabla, schema=cfg.esquema or None))
    return consulta.limit(int(limite)) if limite else consulta


def vista_previa(cfg: Conexion, tabla: str, n: int = FILAS_VISTA_PREVIA) -> pd.DataFrame:
    return leer_tabla_remota(cfg, tabla, limite=n)


def leer_tabla_remota(cfg: Conexion, tabla: str, limite: int | None = None) -> pd.DataFrame:
    """Lee la tabla o vista completa, o sus primeras `limite` filas (en el orden que dé el servidor)."""
    with _conexion_lectura(cfg) as con:
        return pd.read_sql(_consulta(cfg, tabla, limite), con)


def contar_filas_remotas(cfg: Conexion, tabla: str) -> int:
    from sqlalchemy import func, select, table
    with _conexion_lectura(cfg) as con:
        consulta = select(func.count()).select_from(table(tabla, schema=cfg.esquema or None))
        return int(con.execute(consulta).scalar())


def origen_remoto(cfg: Conexion, tabla: str, limite: int | None, resultado: dict) -> dict:
    """Trazabilidad de una tabla remota importada: motor, host, puerto, bd, esquema y tabla.
    Nunca usuario ni contraseña."""
    return {"tipo_fuente": "bd_remota", **cfg.describir(), "tabla_remota": tabla,
            "limite_filas": limite or None,
            "posiblemente_truncada": bool(limite) and resultado["filas"] >= limite,
            "tabla_local": resultado["tabla_local"], "filas": resultado["filas"],
            "n_columnas": len(resultado["columnas"]), "columnas": resultado["columnas"]}


# ---------------------------------------------------------------- errores sin secretos

_CLASIFICACION = [
    (("password authentication failed", "access denied", "authentication failed",
      "no password supplied", "fe_sendauth"),
     "Usuario o contraseña incorrectos (o el usuario no tiene acceso a esa base de datos)."),
    (("timeout expired", "timed out", "timeout"),
     f"Tiempo de espera agotado ({TIMEOUT_CONEXION_S} s): el servidor no responde. Revisa host, puerto, "
     "VPN o cortafuegos."),
    (("could not translate host name", "name or service not known", "nodename nor servname",
      "unknown mysql server host", "getaddrinfo failed", "temporary failure in name resolution"),
     "No se encuentra el host. Revisa el nombre o la IP."),
    (("connection refused", "can't connect to mysql server", "could not connect to server",
      "no route to host", "network is unreachable"),
     "No se puede conectar con el servidor en ese host y puerto (¿está arrancado y accesible?)."),
    (("does not exist", "doesn't exist", "no such table", "unknown database"),
     "La base de datos, el esquema o la tabla no existen (o no son visibles para este usuario)."),
    (("permission denied", "command denied", "insufficient privilege"),
     "El usuario no tiene permiso de lectura sobre ese objeto."),
    (("ssl", "tls"), "Error de SSL/TLS: el servidor no admite SSL o lo exige y no está marcado."),
]


def mensaje_error(exc: BaseException, cfg: Conexion | None = None) -> str:
    """Mensaje claro para el usuario a partir de una excepción de SQLAlchemy o del driver.
    Garantiza que la contraseña no aparece (ni en claro ni codificada en una URL)."""
    detalle = _resumen(getattr(exc, "orig", None) or exc)
    bajo = detalle.lower()
    explicacion = next((texto for claves, texto in _CLASIFICACION if any(c in bajo for c in claves)),
                       "Error al acceder a la base de datos remota.")
    return f"{explicacion} Detalle: {ocultar_secretos(detalle, cfg)}"


def ocultar_secretos(texto: str, cfg: Conexion | None = None) -> str:
    texto = re.sub(r"(://[^:/@\s]*:)[^@\s]*@", r"\1***@", texto)            # usuario:contraseña@ en URLs
    texto = re.sub(r"(?i)(password|passwd|pwd)\s*[=:]\s*\S+", r"\1=***", texto)
    if cfg and cfg.contrasena:
        for variante in {cfg.contrasena, quote(cfg.contrasena, safe=""), quote_plus(cfg.contrasena)}:
            if variante:
                texto = texto.replace(variante, "***")
    return texto


def _resumen(exc, maximo: int = 400) -> str:
    """Primera(s) línea(s) útiles de una excepción, sin el bloque SQL ni el enlace de ayuda de SQLAlchemy."""
    texto = str(exc).strip() or type(exc).__name__
    texto = texto.split("\n[SQL:")[0].split("\n(Background on this error")[0]
    texto = " ".join(texto.split())
    return texto[:maximo] + ("…" if len(texto) > maximo else "")
