"""Acceso a la base SQLite local."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

RUTA_DB = Path(__file__).resolve().parent.parent / "data" / "datos.db"
TABLA_LIMPIA = "datos_limpios"
PREFIJO_PREDICCIONES = "predicciones_"
MINIMO_CONVERSION = 0.9  # % de valores que deben parecer número / fecha para convertir la columna
_PATRON_FECHA = r"^\d{4}-\d{1,2}(-\d{1,2})?([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?)?(Z|[+-]\d{2}:?\d{2})?$"


@contextmanager
def conectar(ruta: Path = RUTA_DB):
    """Conexión que hace commit (o rollback si hay error) y SE CIERRA al salir.

    `with sqlite3.connect(...)` solo gestiona la transacción: la conexión queda abierta,
    y con varias pestañas escribiendo a la vez aparece "database is locked"."""
    con = sqlite3.connect(ruta)
    try:
        with con:
            yield con
    finally:
        con.close()


def _citar(nombre: str) -> str:
    """Identificador SQL entre comillas (una comilla doble en el nombre se duplica)."""
    return '"' + nombre.replace('"', '""') + '"'


def listar_tablas(ruta: Path = RUTA_DB) -> list[str]:
    with conectar(ruta) as con:
        cursor = con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        return [fila[0] for fila in cursor.fetchall()]


def leer_tabla(tabla: str, ruta: Path = RUTA_DB) -> pd.DataFrame:
    if tabla not in listar_tablas(ruta):  # el nombre se valida antes de usarlo en el SQL
        raise ValueError(f"La tabla '{tabla}' no existe en {Path(ruta).name}")
    with conectar(ruta) as con:
        return convertir_tipos(pd.read_sql_query(f"SELECT * FROM {_citar(tabla)}", con))


def convertir_tipos(df: pd.DataFrame) -> pd.DataFrame:
    """SQLite guarda números y fechas a veces como texto. Se convierten las columnas de texto
    en las que al menos el 90 % de los valores son números, o fechas ISO (AAAA-MM[-DD][ hh:mm]).

    Se exige el guion para no tomar como fecha un año suelto ("2019") o un código ("20240101").
    Las fechas con zona horaria (incluso mezclando +01:00 y +02:00) se pasan a UTC sin zona."""
    df = df.copy()
    for col in df.select_dtypes(include="object"):
        valores = df[col].dropna()
        if valores.empty:
            continue
        numeros = pd.to_numeric(valores, errors="coerce")
        if numeros.notna().mean() >= MINIMO_CONVERSION:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            continue
        texto = valores.astype(str).str.strip()
        if texto.str.match(_PATRON_FECHA).mean() < MINIMO_CONVERSION:
            continue
        con_zona = texto.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$").any()
        fechas = pd.to_datetime(df[col], format="ISO8601", errors="coerce", utc=con_zona)
        if fechas.notna().sum() >= MINIMO_CONVERSION * len(valores):
            df[col] = fechas.dt.tz_localize(None) if con_zona else fechas
    return df


def guardar_tabla(df: pd.DataFrame, tabla: str = TABLA_LIMPIA, ruta: Path = RUTA_DB) -> None:
    """Guarda el resultado en una tabla nueva (la reemplaza si existe). Nunca toca la original."""
    with conectar(ruta) as con:
        df.to_sql(tabla, con, if_exists="replace", index=False)
