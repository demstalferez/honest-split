"""Fase 3: Machine Learning (regresión / clasificación con algoritmos clásicos).

El tipo de la variable objetivo decide el problema; el usuario lo confirma en la app.
Validación: 20 % test reservado + CV de 5 folds en el 80 % restante.
Métrica de selección: RMSE (regresión) / F1 macro (clasificación).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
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

MAX_CLASES = 10        # numérica con ≤ 10 valores únicos → se sugiere clasificación
TEST_SIZE = 0.2
N_FOLDS = 5
SEMILLA = 0
MAX_FILAS_SVM = 10_000  # SVM escala mal (O(n²)); por encima se omite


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

    opciones = ["clasificacion", "regresion"]
    if hay_fecha and pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        opciones.append("forecasting")
    return {"sugerencia": tipo, "motivo": motivo, "opciones": opciones}


def columnas_fecha(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


# ---------- Preparación ----------
def preparar_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Separa X / y. Las fechas se convierten en año, mes y día de la semana."""
    datos = df.dropna(subset=[target])
    X = datos.drop(columns=[target]).copy()
    for c in columnas_fecha(X):
        X[f"{c}_anio"], X[f"{c}_mes"], X[f"{c}_dia_semana"] = X[c].dt.year, X[c].dt.month, X[c].dt.dayofweek
        X = X.drop(columns=c)
    return X, datos[target]


def preprocesador(X: pd.DataFrame) -> ColumnTransformer:
    """Numéricas escaladas; categóricas y booleanas en one-hot (máx. 20 categorías por columna)."""
    num = [c for c in X.columns
           if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20,
                              sparse_output=False), cat),
    ])


def separar(X: pd.DataFrame, y: pd.Series, tipo: str):
    """Train/test 80/20 y el splitter de CV, compartido por clásicos y red neuronal."""
    estratificar = tipo == "clasificacion" and y.value_counts().min() >= N_FOLDS
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEMILLA, stratify=y if estratificar else None)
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
            "SVM": SVR(),
        }
    else:
        modelos = {
            "Regresión logística": LogisticRegression(max_iter=1000),
            "Árbol de decisión": DecisionTreeClassifier(random_state=SEMILLA),
            "Random Forest": RandomForestClassifier(random_state=SEMILLA, n_jobs=-1),
            "Gradient Boosting": HistGradientBoostingClassifier(random_state=SEMILLA),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC(),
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
        scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=-1)
        scores = -scores if scoring.startswith("neg_") else scores
        filas.append({"modelo": nombre, "familia": "clásico",
                      "cv_media": float(scores.mean()), "cv_std": float(scores.std())})
        pipelines[nombre] = pipe
        if progreso:
            progreso((i + 1) / len(modelos), nombre)
    return pd.DataFrame(filas), pipelines


def ordenar_resultados(resultados: pd.DataFrame, tipo: str) -> pd.DataFrame:
    return resultados.sort_values("cv_media", ascending=mejor_es_menor(tipo)).reset_index(drop=True)
