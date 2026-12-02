"""Regenera la base SQLite de ejemplo (data/datos.db) a partir de los CSV de data/.

La base .db no se sube a git; los CSV sí. Cada data/*.csv se carga como una
tabla con el nombre del fichero sin extensión (reemplazándola si ya existe).
Crea la base si no existe. Se puede ejecutar desde cualquier directorio:

    .venv/bin/python data/cargar_demo.py
"""

import sqlite3
from pathlib import Path

import pandas as pd

DIR_DATOS = Path(__file__).resolve().parent
RUTA_DB = DIR_DATOS / "datos.db"


def main() -> None:
    csvs = sorted(DIR_DATOS.glob("*.csv"))
    if not csvs:
        print(f"No hay CSV en {DIR_DATOS}")
        return
    con = sqlite3.connect(RUTA_DB)
    try:
        for csv in csvs:
            df = pd.read_csv(csv, encoding="utf-8")
            df.to_sql(csv.stem, con, if_exists="replace", index=False)
            print(f"{csv.stem}: {len(df)} filas, {df.shape[1]} columnas")
    finally:
        con.close()
    print(f"Base de datos: {RUTA_DB}")


if __name__ == "__main__":
    main()
