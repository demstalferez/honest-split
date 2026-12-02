"""Fase 3: orquesta regresión/clasificación (clásicos + red neuronal) y guarda el ganador."""
from pathlib import Path

import joblib
import pandas as pd

from fases import ml
from core.auditoria import ruta_relativa
from fases.red_neuronal import RedNeuronal, evaluar_red


def entrenar_supervisado(df: pd.DataFrame, target: str, tipo: str, incluir_red: bool = True,
                         progreso=None, transf: dict | None = None) -> dict:
    """1. Usa el corte train/test de la Fase 1 (o 80/20 si los datos no lo traen).
    2. CV de 5 folds de todos los modelos en train, incluida una referencia (dummy).
    3. El mejor (que no sea la referencia) se entrena en train y se evalúa una sola vez en test."""
    X, y, particion = ml.preparar_xy(df, target)
    X_tr, X_te, y_tr, y_te, cv = ml.separar(X, y, tipo, particion)
    if len(X_tr) < 2 * ml.N_FOLDS or len(X_te) == 0:
        raise ValueError(f"Hay {len(X_tr)} filas de train y {len(X_te)} de test con objetivo: hacen falta "
                         f"al menos {2 * ml.N_FOLDS} en train y alguna en test.")

    aviso = (lambda f, n: progreso(f * (0.8 if incluir_red else 1), n)) if progreso else None
    tabla, modelos = ml.evaluar_clasicos(X_tr, y_tr, tipo, cv, aviso, transf)
    if incluir_red:
        aviso_red = (lambda f, n: progreso(0.8 + 0.15 * f, n)) if progreso else None
        fila, red = evaluar_red(X_tr, y_tr, tipo, cv, transf, aviso_red)
        tabla = pd.concat([tabla, pd.DataFrame([fila])], ignore_index=True)
        modelos[fila["modelo"]] = red
    tabla = ml.ordenar_resultados(tabla, tipo)

    eleccion = ml.elegir_ganador(tabla, tipo)
    ganador = eleccion["ganador"]
    modelo = modelos[ganador].fit(X_tr, y_tr)
    pred = modelo.predict(X_te)
    if progreso:
        progreso(1.0, "listo")
    return {
        "tipo": tipo, "target": target, "metrica": ml.metrica(tipo)[0],
        "tabla": tabla, "ganador": ganador, "modelo": modelo, **eleccion,
        "particion": "Fase 1" if particion is not None else "aleatoria 80/20",
        "metricas_test": ml.metricas_test(tipo, y_te, pred, modelo, X_te),
        "codificacion": ml.plan_codificacion(X_tr), "transformaciones": transf or {},
        "red": getattr(modelo, "historia", None),
        "predicciones": pd.DataFrame({"indice": X_te.index, "real": y_te.to_numpy(), "prediccion": pred}),
        "tamanos": {"train": len(X_tr), "test": len(X_te), "folds": ml.N_FOLDS},
    }


def guardar_modelo(modelo, carpeta: Path) -> dict:
    """La red va en .keras (+ preprocesado en joblib); los clásicos, pipeline completo en joblib."""
    if isinstance(modelo, RedNeuronal):
        return modelo.guardar(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / "modelo.joblib"
    joblib.dump(modelo, ruta, compress=3)  # un RF de 100k filas pasaba de 700 MB
    return {"modelo": ruta_relativa(ruta)}
