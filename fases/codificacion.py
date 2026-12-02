"""Codificación de categóricas según su cardinalidad y el tipo de modelo.

- Hasta MAX_ONEHOT categorías → one-hot: pocas columnas y sin orden ficticio.
- Más categorías:
    · modelos de árbol (árbol, RF, GB) → ordinal (etiquetas 0..n): a un árbol no le afecta el
      orden ficticio y no multiplica columnas.
    · modelos de distancias o pesos (lineal, KNN, SVM, red) → target encoding con cross-fitting
      (TargetEncoder de sklearn): con etiquetas interpretarían «norte=1 < sur=2» como magnitud.
- Columnas tipo ID (casi un valor distinto por fila) → se excluyen: no generalizan.
"""
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

MAX_ONEHOT = 15
UMBRAL_ID = 0.9  # nº de valores distintos / nº de filas a partir del cual es un identificador
SEMILLA = 0

ARBOL, DISTANCIA = "arbol", "distancia"


def tipo_categorica(serie: pd.Series) -> str:
    """'onehot', 'alta' (muchas categorías) o 'id'."""
    x = serie.dropna()
    n_unicos = x.nunique()
    if len(x) >= 20 and n_unicos / len(x) >= UMBRAL_ID:
        return "id"
    return "onehot" if n_unicos <= MAX_ONEHOT else "alta"


def plan_categoricas(X: pd.DataFrame, categoricas: list[str]) -> dict[str, str]:
    return {c: tipo_categorica(X[c]) for c in categoricas}


def codificador_alta(familia: str):
    """Codificador para categóricas de muchas categorías según la familia del modelo."""
    if familia == ARBOL:
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                              encoded_missing_value=-1)
    return TargetEncoder(random_state=SEMILLA)


def describir(plan: dict[str, str]) -> dict[str, list[str]]:
    """Resumen para la app y la auditoría."""
    salida = {"one-hot": [], "muchas categorías (ordinal en árboles, target encoding en el resto)": [],
              "excluidas por ser tipo ID": []}
    claves = {"onehot": "one-hot", "alta": "muchas categorías (ordinal en árboles, target encoding en el resto)",
              "id": "excluidas por ser tipo ID"}
    for col, tipo in plan.items():
        salida[claves[tipo]].append(col)
    return {k: v for k, v in salida.items() if v}
