"""Fase 3: forecasting. La fecha es el índice y se predice un valor numérico.

- Estacionalidad: fuerza estacional (STL) + autocorrelación en el lag del periodo.
  Si es estacional → SARIMA; si no → ARIMA. Órdenes con auto_arima (AIC); d con test ADF.
- NeuralProphet como alternativa neuronal.
- Validación: el último 20 % de la serie es test (sin mezclar futuro y pasado).
  Gana el de menor RMSE; se reentrena con toda la serie y se predice el horizonte elegido.
"""
import logging
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pmdarima as pm
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

TEST_SIZE = 0.2
SEMILLA = 0
UMBRAL_FUERZA = 0.6   # fuerza estacional STL (0–1)
UMBRAL_ACF = 0.3      # autocorrelación en el lag estacional
MARGEN_REFERENCIA = 0.05  # el ganador debe mejorar la mejor referencia al menos un 5 %
MAX_PERIODO_SARIMA = 24  # periodos mayores (p. ej. 52 semanal) hacen SARIMA inviable

# frecuencia pandas → (periodo estacional, horizonte por defecto)
_DIARIA, _MENSUAL, _TRIMESTRAL, _ANUAL = (7, 30), (12, 12), (4, 8), (1, 5)
FRECUENCIAS = {"h": (24, 48), "H": (24, 48), "B": (5, 20), "D": _DIARIA, "W": (52, 12),
               "M": _MENSUAL, "MS": _MENSUAL, "ME": _MENSUAL,
               "Q": _TRIMESTRAL, "QS": _TRIMESTRAL, "QE": _TRIMESTRAL,
               "Y": _ANUAL, "YS": _ANUAL, "YE": _ANUAL, "A": _ANUAL, "AS": _ANUAL}


# ---------- Serie ----------
def preparar_serie(df: pd.DataFrame, col_fecha: str, target: str) -> tuple[pd.Series, str]:
    """Serie ordenada con frecuencia regular. Fechas repetidas → media; huecos → interpolación."""
    s = df[[col_fecha, target]].dropna().groupby(col_fecha)[target].mean().sort_index()
    freq = pd.infer_freq(s.index) if len(s) >= 3 else None
    if freq is None:  # irregular: se toma el salto más habitual
        freq = pd.tseries.frequencies.to_offset(s.index.to_series().diff().mode().iloc[0]).freqstr
    s = s.asfreq(freq).interpolate()
    s.index.name, s.name = "ds", "y"
    return s, freq


def info_frecuencia(freq: str) -> tuple[int, int]:
    """(periodo estacional, horizonte por defecto) según la frecuencia."""
    base = pd.tseries.frequencies.to_offset(freq).name.split("-")[0]  # "W-SUN" → "W"
    return FRECUENCIAS.get(base, (1, 10))


def detectar_estacionalidad(s: pd.Series, periodo: int) -> dict:
    info = {"periodo": periodo, "fuerza_stl": None, "acf_periodo": None, "estacional": False}
    if periodo < 2 or len(s) < 2 * periodo + 1:
        info["motivo"] = "serie demasiado corta o sin periodo estacional"
        return info
    res = STL(s, period=periodo, robust=True).fit()
    fuerza = max(0.0, 1 - np.var(res.resid) / np.var(res.seasonal + res.resid))
    autocorr = float(acf(s, nlags=periodo)[periodo])
    info.update(fuerza_stl=float(fuerza), acf_periodo=autocorr,
                estacional=bool(fuerza >= UMBRAL_FUERZA and autocorr >= UMBRAL_ACF))
    if info["estacional"] and periodo > MAX_PERIODO_SARIMA:
        info.update(estacional=False,
                    motivo=f"periodo {periodo} demasiado largo para SARIMA; se usa ARIMA")
    return info


def _metricas(real, pred) -> dict:
    return {"RMSE": float(root_mean_squared_error(real, pred)),
            "MAE": float(mean_absolute_error(real, pred))}


# ---------- ARIMA / SARIMA ----------
def ajustar_arima(train: pd.Series, estac: dict) -> pm.arima.ARIMA:
    m = estac["periodo"] if estac["estacional"] else 1
    d = pm.arima.ndiffs(train, test="adf")
    D = pm.arima.nsdiffs(train, m=m) if m > 1 else 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pm.auto_arima(train, d=d, D=D, seasonal=m > 1, m=m, information_criterion="aic",
                             stepwise=True, suppress_warnings=True, error_action="ignore")


def describir_arima(modelo) -> dict:
    return {"order": modelo.order, "seasonal_order": modelo.seasonal_order, "aic": float(modelo.aic())}


# ---------- NeuralProphet ----------
def _a_df(s: pd.Series) -> pd.DataFrame:
    """NeuralProphet exige columnas 'ds' (fecha) e 'y'."""
    return pd.DataFrame({"ds": s.index, "y": s.to_numpy()})


def ajustar_neuralprophet(train: pd.Series, freq: str):
    from neuralprophet import NeuralProphet, set_log_level, set_random_seed  # import lento
    from neuralprophet.logger import MetricsLogger
    set_log_level("ERROR")
    set_random_seed(SEMILLA)
    logging.getLogger("NP").setLevel(logging.ERROR)
    # Lightning escribe logs y checkpoints en el directorio actual: se mandan a un temporal
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo = NeuralProphet(trainer_config={"default_root_dir": tmp})
        modelo.metrics_logger = MetricsLogger(save_dir=tmp)  # por defecto usa os.getcwd()
        modelo.fit(_a_df(train), freq=freq, progress=None)
    return modelo


def predecir_neuralprophet(modelo, historia: pd.Series, periodos: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        futuro = modelo.make_future_dataframe(_a_df(historia), periods=periodos)
        return modelo.predict(futuro)["yhat1"].to_numpy()[-periodos:]


# ---------- Flujo completo ----------
def evaluar(s: pd.Series, freq: str, progreso=None) -> dict:
    """Compara ARIMA/SARIMA y NeuralProphet en el último 20 % de la serie."""
    n_test = max(1, int(len(s) * TEST_SIZE))
    train, test = s.iloc[:-n_test], s.iloc[-n_test:]
    periodo, _ = info_frecuencia(freq)
    estac = detectar_estacionalidad(train, periodo)
    nombre_arima = "SARIMA" if estac["estacional"] else "ARIMA"
    resultados, preds = [], {}

    if progreso:
        progreso(0.1, nombre_arima)
    arima = ajustar_arima(train, estac)
    preds[nombre_arima] = np.asarray(arima.predict(n_test))
    resultados.append({"modelo": nombre_arima, **_metricas(test, preds[nombre_arima]),
                       "parametros": describir_arima(arima)})

    if progreso:
        progreso(0.5, "NeuralProphet")
    npm = ajustar_neuralprophet(train, freq)
    preds["NeuralProphet"] = predecir_neuralprophet(npm, train, n_test)
    resultados.append({"modelo": "NeuralProphet", **_metricas(test, preds["NeuralProphet"]),
                       "parametros": {}})

    # Referencias: si un modelo no mejora esto, no aporta nada. Nunca pueden ganar.
    for nombre, pred in predicciones_referencia(train, n_test, estac).items():
        preds[nombre] = pred
        resultados.append({"modelo": nombre, **_metricas(test, pred), "parametros": {}})

    tabla = pd.DataFrame(resultados).sort_values("RMSE").reset_index(drop=True)
    tabla.insert(1, "familia", np.where(tabla["modelo"].str.startswith("Naive"), "referencia", "modelo"))
    modelos = tabla[tabla["familia"] == "modelo"]
    ganador = modelos.iloc[0]
    mejor_ref = float(tabla.loc[tabla["familia"] == "referencia", "RMSE"].min())
    mejora = (mejor_ref - ganador["RMSE"]) / mejor_ref if mejor_ref else 0.0
    return {"estacionalidad": estac, "n_test": n_test, "tabla": tabla,
            "ganador": ganador["modelo"], "supera_referencia": bool(mejora >= MARGEN_REFERENCIA),
            "mejora_vs_referencia": float(mejora), "test": test, "predicciones_test": preds}


def predicciones_referencia(train: pd.Series, n: int, estac: dict) -> dict[str, np.ndarray]:
    """Naive: repite el último valor. Naive estacional: repite el último ciclo completo."""
    refs = {"Naive (último valor)": np.repeat(train.iloc[-1], n)}
    m = estac["periodo"]
    if m > 1 and len(train) >= m:
        ciclo = train.iloc[-m:].to_numpy()
        refs["Naive estacional"] = np.resize(ciclo, n)
    return refs


def reentrenar_y_predecir(s: pd.Series, freq: str, ganador: str, estac: dict, horizonte: int):
    """Ajusta el ganador con toda la serie y predice el horizonte."""
    fechas = pd.date_range(s.index[-1], periods=horizonte + 1, freq=freq)[1:]
    if ganador == "NeuralProphet":
        modelo = ajustar_neuralprophet(s, freq)
        pred = predecir_neuralprophet(modelo, s, horizonte)
    else:
        modelo = ajustar_arima(s, estac)
        pred = np.asarray(modelo.predict(horizonte))
    return modelo, pd.Series(pred, index=fechas, name="prediccion")


def guardar_modelo(modelo, ganador: str, carpeta: Path) -> str:
    carpeta.mkdir(parents=True, exist_ok=True)
    if ganador == "NeuralProphet":
        from neuralprophet import save
        ruta = carpeta / "neuralprophet.np"
        save(modelo, str(ruta))
    else:
        ruta = carpeta / f"{ganador.lower()}.joblib"
        joblib.dump(modelo, ruta)
    return str(ruta)
