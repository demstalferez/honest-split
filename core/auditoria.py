"""Memoria del experimento: registra cada paso en un JSON para poder auditarlo y reproducirlo.

Cada experimento guarda su entorno (versiones, commit de git, semillas, base de datos) y cada
paso que cambia los datos lleva la huella (hash, filas, columnas) del resultado.
"""
import hashlib
import json
import math
import os
import platform
import subprocess
import uuid
from datetime import date, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
CARPETA = RAIZ / "experimentos"
LIBRERIAS = ("pandas", "numpy", "scikit-learn", "scipy", "statsmodels", "pmdarima", "neuralprophet",
             "torch", "keras", "streamlit", "plotly")


class Auditoria:
    def __init__(self, nombre: str = "experimento", origen: dict | None = None):
        self.id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        self.ruta = CARPETA / f"{self.id}.json"
        self.datos = {"id": self.id, "nombre": nombre, "creado": _ahora(), "entorno": entorno(),
                      "origen": origen or {}, "entrenamientos_reservados": 0, "pasos": []}
        self._guardar()

    def registrar(self, fase: str, accion: str, detalle: dict | None = None,
                  df: pd.DataFrame | None = None) -> None:
        """Añade un paso y lo escribe a disco inmediatamente. Con `df`, guarda su huella."""
        paso = {"n": len(self.datos["pasos"]) + 1, "fecha": _ahora(),
                "fase": fase, "accion": accion, "detalle": detalle or {}}
        if df is not None:
            paso["datos"] = huella(df)
        self.datos["pasos"].append(paso)
        self._guardar()

    @property
    def carpeta(self) -> Path:
        """Carpeta de artefactos del experimento (modelos guardados)."""
        return CARPETA / self.id

    def nuevo_entrenamiento(self, etiqueta: str) -> tuple[Path, str]:
        """Subcarpeta y tabla de predicciones únicas para cada entrenamiento. El número se
        reserva en el JSON al pedirlo: aunque un entrenamiento falle, el siguiente no lo reutiliza."""
        self.datos["entrenamientos_reservados"] += 1
        self._guardar()
        sufijo = f"{self.datos['entrenamientos_reservados']:02d}_{etiqueta}"
        return self.carpeta / sufijo, f"predicciones_{self.id}_{sufijo}"

    @property
    def pasos(self) -> list[dict]:
        return self.datos["pasos"]

    def _guardar(self) -> None:
        """Escritura atómica: si el proceso muere a mitad, el JSON anterior sigue intacto."""
        CARPETA.mkdir(exist_ok=True)
        texto = json.dumps(_a_json(self.datos), indent=2, ensure_ascii=False, allow_nan=False)
        temporal = self.ruta.with_suffix(".json.tmp")
        temporal.write_text(texto, encoding="utf-8")
        os.replace(temporal, self.ruta)


def ruta_relativa(ruta) -> str:
    """Ruta relativa al proyecto: la absoluta revelaría el usuario del sistema (/Users/<nombre>/...)
    en el JSON y en la app."""
    ruta = Path(ruta).resolve()
    try:
        return str(ruta.relative_to(RAIZ))
    except ValueError:
        return ruta.name


def huella(df: pd.DataFrame) -> dict:
    """Identifica exactamente unos datos: si el hash coincide, son los mismos valores."""
    h = pd.util.hash_pandas_object(df, index=True).to_numpy()
    return {"hash": hashlib.sha256(h.tobytes()).hexdigest()[:16], "filas": len(df),
            "columnas": {c: str(t) for c, t in df.dtypes.items()}}


def entorno() -> dict:
    """Lo necesario para reproducir el experimento: versiones, código y semillas."""
    versiones = {}
    for lib in LIBRERIAS:
        try:
            versiones[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            versiones[lib] = None
    return {"python": platform.python_version(), "sistema": f"{platform.system()} {platform.machine()}",
            "librerias": versiones, "git": _git(), "semillas": _semillas()}


def _git() -> dict:
    def cmd(*args):
        try:
            return subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": cmd("rev-parse", "HEAD"), "cambios_sin_commit": bool(cmd("status", "--porcelain"))}


def _semillas() -> dict:
    from fases import ml, particion, preprocesamiento  # import local: evita ciclos al arrancar
    return {"particion": particion.SEMILLA, "ml": ml.SEMILLA, "n_folds": ml.N_FOLDS,
            "test_size": particion.TEST_SIZE, "umbral_nulos": preprocesamiento.UMBRAL_NULOS}


def _a_json(valor):
    """Convierte tipos de numpy/pandas a JSON estándar sin perder información
    (antes default=str truncaba arrays con '...' y escribía NaN, que no es JSON válido)."""
    if isinstance(valor, dict):
        return {str(k): _a_json(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple, set)):
        return [_a_json(v) for v in valor]
    if isinstance(valor, np.ndarray):
        return [_a_json(v) for v in valor.tolist()]
    if isinstance(valor, np.generic):
        valor = valor.item()
    if isinstance(valor, float):
        return None if math.isnan(valor) or math.isinf(valor) else valor
    if isinstance(valor, (pd.Timestamp, datetime, date)):
        return valor.isoformat()
    if valor is None or isinstance(valor, (str, int, bool)):
        return valor
    if valor is pd.NaT or (not isinstance(valor, (str, bytes)) and pd.isna(valor) is True):
        return None
    return str(valor)


def _ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")
