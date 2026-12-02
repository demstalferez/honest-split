"""Corte train/test fijado en la Fase 1, ANTES de reparar los datos.

Todo lo que "aprende" de los datos en la Fase 1 (límites de outliers, medias, KNN de imputación)
se ajusta solo con train y se aplica a todo; la Fase 3 evalúa en ese mismo test.
Así el test nunca influye en cómo se reparan los datos (sin fuga de datos).
"""
import pandas as pd
from sklearn.model_selection import train_test_split

COL_PARTICION = "__particion"
TEST_SIZE = 0.2
SEMILLA = 0


def crear_particion(df: pd.DataFrame, target: str, col_fecha: str | None = None,
                    estratificar: bool = False) -> tuple[pd.Series, dict]:
    """Devuelve una serie 'train'/'test' alineada con df y el detalle para la auditoría.

    - Con col_fecha: corte temporal, el último 20 % de las fechas es test (no se mezcla futuro y pasado).
    - Sin ella: corte aleatorio con semilla; estratificado por el objetivo si se pide y es posible.
    Las filas sin objetivo van a train: no se pueden evaluar, pero sí ayudan a reparar features.
    """
    particion = pd.Series("train", index=df.index, name=COL_PARTICION)
    con_objetivo = df[target].notna()

    if col_fecha:
        fechas = df.loc[con_objetivo, col_fecha]
        corte = fechas.quantile(1 - TEST_SIZE, interpolation="lower")  # una fecha real de los datos
        particion[con_objetivo & (df[col_fecha] > corte)] = "test"
        detalle = {"tipo": "temporal", "col_fecha": col_fecha, "corte": str(corte)}
    else:
        y = df.loc[con_objetivo, target]
        estrat = estratificar and y.value_counts().min() >= 2
        _, idx_test = train_test_split(y.index, test_size=TEST_SIZE, random_state=SEMILLA,
                                       stratify=y if estrat else None)
        particion[idx_test] = "test"
        detalle = {"tipo": "aleatorio", "semilla": SEMILLA, "estratificado": bool(estrat)}

    detalle.update(target=target, test_size=TEST_SIZE,
                   n_train=int((particion == "train").sum()), n_test=int((particion == "test").sum()),
                   filas_sin_objetivo=int((~con_objetivo).sum()))
    return particion, detalle


def mascara_train(df: pd.DataFrame) -> pd.Series:
    """True en las filas de train. Sin partición (datos antiguos) todo cuenta como train."""
    if COL_PARTICION not in df:
        return pd.Series(True, index=df.index)
    return df[COL_PARTICION] == "train"
