"""Acceso a la base SQLite local."""
import sqlite3
from pathlib import Path

import pandas as pd

RUTA_DB = Path(__file__).resolve().parent.parent / "data" / "datos.db"
TABLA_LIMPIA = "datos_limpios"


def conectar(ruta: Path = RUTA_DB) -> sqlite3.Connection:
    return sqlite3.connect(ruta)


def listar_tablas(ruta: Path = RUTA_DB) -> list[str]:
    with conectar(ruta) as con:
        filas = con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    return [f[0] for f in filas]


def leer_tabla(tabla: str, ruta: Path = RUTA_DB) -> pd.DataFrame:
    if tabla not in listar_tablas(ruta):
        raise ValueError(f"La tabla '{tabla}' no existe en {ruta}")
    with conectar(ruta) as con:
        return convertir_fechas(pd.read_sql_query(f'SELECT * FROM "{tabla}"', con))


def convertir_fechas(df: pd.DataFrame, minimo: float = 0.9) -> pd.DataFrame:
    """SQLite guarda las fechas como texto: se convierten las columnas de texto
    en las que al menos el 90 % de los valores son fechas ISO."""
    df = df.copy()
    for col in df.select_dtypes(include="object"):
        valores = df[col].dropna()
        if valores.empty:
            continue
        fechas = pd.to_datetime(valores, format="ISO8601", errors="coerce")
        if fechas.notna().mean() >= minimo:
            df[col] = pd.to_datetime(df[col], format="ISO8601", errors="coerce")
    return df


def guardar_tabla(df: pd.DataFrame, tabla: str = TABLA_LIMPIA, ruta: Path = RUTA_DB) -> None:
    """Guarda el resultado en una tabla nueva (la reemplaza si existe). Nunca toca la original."""
    with conectar(ruta) as con:
        df.to_sql(tabla, con, if_exists="replace", index=False)
