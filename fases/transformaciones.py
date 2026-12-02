"""Transformaciones para variables muy asimétricas o con mucha distancia entre valores.

Regla (se calcula SOLO con train y el usuario puede desactivarla columna a columna):
- numérica continua con |asimetría| > 1, o positiva con max/min > 100 → se propone transformar
- si todos sus valores son ≥ 0 → log1p (log(1 + x)); si hay negativos → Yeo-Johnson
Las features transformadas solo afectan a los modelos de distancias/pesos (lineal, KNN, SVM, red):
a un árbol una transformación monótona no le cambia nada.
El objetivo de regresión se transforma con TransformedTargetRegressor: el modelo aprende en la
escala transformada, pero predicciones y métricas vuelven a la escala original.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import FunctionTransformer, PowerTransformer

UMBRAL_ASIMETRIA = 1.0
UMBRAL_RATIO = 100.0
LOG1P, YEO_JOHNSON = "log1p", "yeo-johnson"


def sugerir(serie: pd.Series) -> dict:
    """Diagnóstico de una columna numérica (de train) y la transformación sugerida."""
    x = serie.dropna().astype(float)
    if len(x) < 8 or x.nunique() <= 10:  # pocos datos, constante o discreta: no se toca
        return {"asimetria": None, "ratio_max_min": None, "sugerida": None}
    asim = float(x.skew())
    positivos = x[x > 0]
    ratio = float(positivos.max() / positivos.min()) if len(positivos) and (x >= 0).all() else None
    dispersa = abs(asim) > UMBRAL_ASIMETRIA or (ratio is not None and ratio > UMBRAL_RATIO)
    sugerida = (LOG1P if (x >= 0).all() else YEO_JOHNSON) if dispersa else None
    return {"asimetria": round(asim, 2), "ratio_max_min": round(ratio, 1) if ratio else None,
            "sugerida": sugerida}


def plan(X_train: pd.DataFrame, numericas: list[str], y_train: pd.Series | None = None) -> dict:
    """{'X': {col: diagnóstico}, 'y': diagnóstico o None}."""
    return {"X": {c: sugerir(X_train[c]) for c in numericas},
            "y": sugerir(y_train) if y_train is not None else None}


def _log1p_seguro(x):
    # en test puede aparecer un negativo que no estaba en train: se recorta a 0 en vez de dar NaN
    return np.log1p(np.clip(x, 0, None))


def transformador(metodo: str):
    """Transformador de sklearn para las features."""
    if metodo == LOG1P:
        return FunctionTransformer(_log1p_seguro, inverse_func=np.expm1, feature_names_out="one-to-one")
    return PowerTransformer(method="yeo-johnson", standardize=False)


class RegresorLog(RegressorMixin, BaseEstimator):
    """Aprende sobre log1p(y) y devuelve predicciones en la escala original corregidas.

    Deshacer el log con expm1 da la MEDIANA condicional, no la media: infraestima de forma
    sistemática y empeora el RMSE (en pruebas, R² de test 0,88 → 0,79). Se corrige con el
    factor de smearing de Duan: media de exp(residuos) en train."""

    def __init__(self, regressor=None):
        self.regressor = regressor

    def fit(self, X, y):
        y_log = _log1p_seguro(np.asarray(y, dtype=float))
        self.regressor_ = clone(self.regressor).fit(X, y_log)
        residuos = y_log - self.regressor_.predict(X)
        self.smearing_ = float(np.mean(np.exp(residuos)))
        return self

    def predict(self, X):
        return np.exp(self.regressor_.predict(X)) * self.smearing_ - 1


def envolver_objetivo(estimador, metodo: str | None):
    """Aplica la transformación al objetivo de regresión (métricas en escala original)."""
    if not metodo:
        return estimador
    if metodo == LOG1P:
        return RegresorLog(estimador)
    return TransformedTargetRegressor(regressor=estimador, transformer=PowerTransformer(method="yeo-johnson"))


def aplicar_y(y: np.ndarray, metodo: str | None, ajuste=None):
    """Para la red neuronal (no es un estimador de sklearn): devuelve (y transformada, ajuste)."""
    y = np.asarray(y, dtype=float)
    if metodo == LOG1P:
        return _log1p_seguro(y), None
    if metodo == YEO_JOHNSON:
        ajuste = ajuste or PowerTransformer(method="yeo-johnson", standardize=False).fit(y.reshape(-1, 1))
        return ajuste.transform(y.reshape(-1, 1)).ravel(), ajuste
    return y, None


def invertir_y(y: np.ndarray, metodo: str | None, ajuste=None, smearing: float = 1.0) -> np.ndarray:
    if metodo == LOG1P:
        return np.exp(y) * smearing - 1  # smearing de Duan: ver RegresorLog
    if metodo == YEO_JOHNSON:
        return ajuste.inverse_transform(np.asarray(y).reshape(-1, 1)).ravel()
    return y
