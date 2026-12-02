"""Memoria del experimento: registra cada paso en un JSON para poder auditarlo."""
import json
import uuid
from datetime import datetime
from pathlib import Path

CARPETA = Path(__file__).resolve().parent.parent / "experimentos"


class Auditoria:
    def __init__(self, nombre: str = "experimento"):
        self.id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        self.ruta = CARPETA / f"{self.id}.json"
        self.datos = {"id": self.id, "nombre": nombre, "creado": _ahora(), "pasos": []}
        self._guardar()

    def registrar(self, fase: str, accion: str, detalle: dict | None = None) -> None:
        """Añade un paso y lo escribe a disco inmediatamente."""
        self.datos["pasos"].append(
            {"n": len(self.datos["pasos"]) + 1, "fecha": _ahora(),
             "fase": fase, "accion": accion, "detalle": detalle or {}}
        )
        self._guardar()

    @property
    def carpeta(self) -> Path:
        """Carpeta de artefactos del experimento (modelos guardados)."""
        return CARPETA / self.id

    def nuevo_entrenamiento(self, etiqueta: str) -> tuple[Path, str]:
        """Subcarpeta y nombre de tabla de predicciones únicos para cada entrenamiento,
        para que entrenar varias veces en el mismo experimento no sobrescriba nada."""
        n = sum(1 for p in self.pasos if p["fase"] == "ml" and p["accion"] != "tipo_problema") + 1
        sufijo = f"{n:02d}_{etiqueta}"
        return self.carpeta / sufijo, f"predicciones_{self.id}_{sufijo}"

    @property
    def pasos(self) -> list[dict]:
        return self.datos["pasos"]

    def _guardar(self) -> None:
        CARPETA.mkdir(exist_ok=True)
        self.ruta.write_text(json.dumps(self.datos, indent=2, ensure_ascii=False, default=str),
                             encoding="utf-8")


def _ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")
