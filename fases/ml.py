"""Fase 3: Machine Learning (regresión / clasificación con algoritmos clásicos).

El tipo de la variable objetivo decide el problema; el usuario lo confirma en la app.
Validación: 20 % test reservado + CV de 5 folds en el 80 % restante.
Métrica de selección: RMSE (regresión) / F1 macro (clasificación).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, r2_score,
                             root_mean_squared_error)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from fases.particion import COL_PARTICION

MAX_CLASES = 10        # numérica con ≤ 10 valores únicos → se sugiere clasificación
TEST_SIZE = 0.2
N_FOLDS = 5
SEMILLA = 0
MAX_FILAS_SVM = 10_000  # SVM escala mal (O(n²)); por encima se omite
REFERENCIA = "Referencia (dummy)"  # baseline: media / clase mayoritaria; nunca puede ganar
MARGEN_BASELINE = 0.05  # el ganador debe mejorar la referencia al menos un 5 %


# ---------- Tipo de problema ----------
def sugerir_problema(df: pd.DataFrame, target: str) -> dict:
    """Sugerencia automática; el usuario la confirma en la app.

    - bool / object               → clasificación
    - numérica con pocas clases   → clasificación (sugerida)
    - numérica                    → regresión
    - hay columna datetime        → forecasting posible (fecha = índice, target numérico)
    """
    s = df[target]
    hay_fecha = bool(columnas_fecha(df.drop(columns=[target])))

    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        tipo, motivo = "clasificacion", f"'{target}' es {s.dtype}"
    elif s.nunique() <= MAX_CLASES:
        tipo, motivo = "clasificacion", f"'{target}' es numérica con solo {s.nunique()} valores únicos"
    else:
        tipo, motivo = "regresion", f"'{target}' es numérica continua"

    # regresión solo tiene sentido con un objetivo numérico (o bool 0/1)
    opciones = ["clasificacion", "regresion"] if pd.api.types.is_numeric_dtype(s) else ["clasificacion"]
    if hay_fecha and pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        opciones.append("forecasting")
    return {"sugerencia": tipo, "motivo": motivo, "opciones": opciones}


def columnas_fecha(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


# ---------- Preparación ----------
def preparar_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    """Separa X / y / partición. Las fechas se convierten en año, mes y día de la semana.

    Se quitan de X: la partición y `<target>_outlier` (se calculó a partir del objetivo:
    usarla como feature filtraría el resultado)."""
    datos = df.dropna(subset=[target])
    particion = datos[COL_PARTICION] if COL_PARTICION in datos else None
    fuera = [c for c in (target, COL_PARTICION, f"{target}_outlier") if c in datos]
    X = datos.drop(columns=fuera).copy()
    for c in columnas_fecha(X):
        X[f"{c}_anio"], X[f"{c}_mes"], X[f"{c}_dia_semana"] = X[c].dt.year, X[c].dt.month, X[c].dt.dayofweek
        X = X.drop(columns=c)
    num = [c for c in X.columns if _es_num(X[c])]
    X[num] = X[num].replace([np.inf, -np.inf], np.nan)  # ±inf rompe todos los modelos: pasa a nulo
    for c in X.columns.difference(num):
        X[c] = _a_texto(X[c])  # columnas sucias con 1 y "z" mezclados tumban el OneHotEncoder
    y = datos[target]
    if y.dtype == object:
        y = _a_texto(y)
    return X, y, particion


def _es_num(serie: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)


def _a_texto(serie: pd.Series) -> pd.Series:
    """Categórica a texto uniforme, conservando los nulos como nulos (no como 'nan')."""
    return serie.astype(object).where(serie.isna(), serie.astype(str)).astype(object)


def preprocesador(X: pd.DataFrame) -> ColumnTransformer:
    """Numéricas escaladas; categóricas y booleanas en one-hot (máx. 20 categorías por columna).

    Lleva un imputador de red de seguridad (mediana / moda, ajustado dentro de cada fold): si
    llegan nulos a la Fase 3 (p. ej. no se imputó en la Fase 1) los modelos no fallan."""
    num = [c for c in X.columns if _es_num(X[c])]
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20,
                                                sparse_output=False))]), cat),
    ])


def separar(X: pd.DataFrame, y: pd.Series, tipo: str, particion: pd.Series | None = None):
    """Train/test y el splitter de CV, compartido por clásicos y red neuronal.

    Si los datos traen la partición de la Fase 1 se respeta: es el mismo test que no se usó
    para reparar los datos. Si no (datos antiguos), corte aleatorio 80/20."""
    if particion is not None:
        es_test = particion == "test"
        X_tr, X_te, y_tr, y_te = X[~es_test], X[es_test], y[~es_test], y[es_test]
    else:
        estrat = tipo == "clasificacion" and y.value_counts().min() >= 2
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=SEMILLA, stratify=y if estrat else None)
    estratificar = tipo == "clasificacion" and y_tr.value_counts().min() >= N_FOLDS
    cv = (StratifiedKFold if estratificar else KFold)(N_FOLDS, shuffle=True, random_state=SEMILLA)
    return X_tr, X_te, y_tr, y_te, cv


# ---------- Modelos ----------
def modelos_clasicos(tipo: str, n_filas: int) -> dict:
    if tipo == "regresion":
        modelos = {
            "Regresión lineal": LinearRegression(),
            "Árbol de decisión": DecisionTreeRegressor(random_state=SEMILLA),
            "Random Forest": RandomForestRegressor(random_state=SEMILLA, n_jobs=-1),
            "Gradient Boosting": HistGradientBoostingRegressor(random_state=SEMILLA),
            "KNN": KNeighborsRegressor(),
            # SVR usa un margen epsilon absoluto: sin escalar el objetivo no aprende nada
            "SVM": TransformedTargetRegressor(SVR(), transformer=StandardScaler()),
            REFERENCIA: DummyRegressor(strategy="mean"),
        }
    else:
        modelos = {
            "Regresión logística": LogisticRegression(max_iter=1000),
            "Árbol de decisión": DecisionTreeClassifier(random_state=SEMILLA),
            "Random Forest": RandomForestClassifier(random_state=SEMILLA, n_jobs=-1),
            "Gradient Boosting": HistGradientBoostingClassifier(random_state=SEMILLA),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC(),
            REFERENCIA: DummyClassifier(strategy="most_frequent"),
        }
    if n_filas > MAX_FILAS_SVM:
        modelos.pop("SVM")
    return modelos


def metrica(tipo: str) -> tuple[str, str]:
    """(nombre legible, scoring de sklearn)."""
    return ("RMSE", "neg_root_mean_squared_error") if tipo == "regresion" else ("F1 macro", "f1_macro")


def puntuar(tipo: str, y_real, y_pred) -> float:
    """La métrica de selección, en el mismo sentido que la muestra la app."""
    if tipo == "regresion":
        return float(root_mean_squared_error(y_real, y_pred))
    return float(f1_score(y_real, y_pred, average="macro"))


def metricas_test(tipo: str, y_real, y_pred) -> dict:
    if tipo == "regresion":
        return {"RMSE": float(root_mean_squared_error(y_real, y_pred)),
                "MAE": float(mean_absolute_error(y_real, y_pred)),
                "R2": float(r2_score(y_real, y_pred))}
    return {"F1 macro": float(f1_score(y_real, y_pred, average="macro")),
            "accuracy": float(accuracy_score(y_real, y_pred))}


def mejor_es_menor(tipo: str) -> bool:
    return tipo == "regresion"


def evaluar_clasicos(X_tr, y_tr, tipo: str, cv, progreso=None) -> tuple[pd.DataFrame, dict]:
    """CV de cada modelo sobre el 80 % de entrenamiento. Devuelve la tabla y los pipelines."""
    _, scoring = metrica(tipo)
    filas, pipelines = [], {}
    modelos = modelos_clasicos(tipo, len(X_tr))
    for i, (nombre, modelo) in enumerate(modelos.items()):
        pipe = Pipeline([("prep", preprocesador(X_tr)), ("modelo", modelo)])
        error = None
        try:
            # error_score=nan: un fold que falla no tumba a los demás modelos
            scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=-1,
                                     error_score=np.nan)
            scores = -scores if scoring.startswith("neg_") else scores
            if np.isnan(scores).any():
                error = f"{int(np.isnan(scores).sum())} de {len(scores)} folds fallaron"
        except Exception as e:  # noqa: BLE001 - se informa en la tabla en vez de romper la app
            scores, error = np.array([np.nan]), str(e)[:200]
        familia = "referencia" if nombre == REFERENCIA else "clásico"
        filas.append({"modelo": nombre, "familia": familia, "cv_media": float(np.nanmean(scores))
                      if not np.isnan(scores).all() else np.nan,
                      "cv_std": float(np.nanstd(scores)) if not np.isnan(scores).all() else np.nan,
                      "error": error})
        pipelines[nombre] = pipe
        if progreso:
            progreso((i + 1) / len(modelos), nombre)
    return pd.DataFrame(filas), pipelines


def ordenar_resultados(resultados: pd.DataFrame, tipo: str) -> pd.DataFrame:
    return resultados.sort_values("cv_media", ascending=mejor_es_menor(tipo)).reset_index(drop=True)


def elegir_ganador(tabla: pd.DataFrame, tipo: str) -> dict:
    """El mejor modelo que no sea la referencia, y si la supera con margen suficiente."""
    candidatos = tabla[(tabla["familia"] != "referencia") & tabla["cv_media"].notna()]
    if candidatos.empty:
        errores = "; ".join(f"{m}: {e}" for m, e in zip(tabla["modelo"], tabla.get("error", [])) if e)
        raise ValueError(f"Ningún modelo pudo entrenarse. {errores}")
    mejor = candidatos.iloc[0]
    ref = tabla.loc[tabla["familia"] == "referencia", "cv_media"]
    if ref.empty:
        return {"ganador": mejor["modelo"], "supera_referencia": None, "mejora_vs_referencia": None}
    ref = float(ref.iloc[0])
    if mejor_es_menor(tipo):
        mejora = (ref - mejor["cv_media"]) / ref if ref else 0.0
    else:
        mejora = (mejor["cv_media"] - ref) / ref if ref else float(mejor["cv_media"] > 0)
    return {"ganador": mejor["modelo"], "supera_referencia": bool(mejora >= MARGEN_BASELINE),
            "mejora_vs_referencia": float(mejora)}
