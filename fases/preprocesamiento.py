"""Fase 1: preprocesamiento y reparación (distribución, outliers y nulos)."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.preprocessing import StandardScaler, TargetEncoder

from fases import codificacion as cod

UMBRAL_NULOS = 0.06  # por columna
MUESTRA_SHAPIRO = 500
UMBRAL_Z_ROBUSTO = 3.5  # |x - mediana| / (1.4826·MAD); estándar de Iglewicz y Hoaglin
ACCIONES_OUTLIERS = ("recortar", "eliminar", "marcar", "ignorar")
MAX_VALORES_DISCRETA = 10   # numérica entera con ≤ 10 valores (0/1, escalas 1-5...) → se trata como categórica


def es_discreta(serie: pd.Series) -> bool:
    """Numérica con pocos valores enteros: 0/1 de SQLite, escalas 1-5, códigos... No es continua:
    ni la media (2.98) ni IQR (marca la clase minoritaria entera como outlier) tienen sentido."""
    if not _es_numerica(serie):
        return False
    x = serie.dropna()
    return 0 < x.nunique() <= MAX_VALORES_DISCRETA and bool(np.all(np.mod(x, 1) == 0))


def apta_para_outliers(serie: pd.Series) -> bool:
    """Solo numéricas continuas y no constantes."""
    return _es_numerica(serie) and not es_discreta(serie) and serie.dropna().nunique() > 1


# ---------- Distribución ----------
def comprobar_distribucion(serie: pd.Series, alfa: float = 0.05) -> dict:
    """Decide si la columna es aproximadamente normal y qué método de outliers conviene."""
    x = serie.dropna()
    if len(x) < 8 or x.nunique() <= 1:  # pocos datos o constante: Shapiro no informa nada
        return {"normal": False, "p_valor": None, "asimetria": None, "metodo_sugerido": "iqr"}
    # Con miles de datos Shapiro rechaza desviaciones irrelevantes: se usa una muestra de 500
    muestra = x.sample(min(len(x), MUESTRA_SHAPIRO), random_state=0)
    p = float(stats.shapiro(muestra).pvalue)
    normal = p > alfa
    return {"normal": normal, "p_valor": p, "asimetria": float(x.skew()),
            "metodo_sugerido": "zscore" if normal else "iqr"}


# ---------- Outliers ----------
def limites_outliers(serie: pd.Series, metodo: str, train: pd.Series | None = None) -> tuple[float, float]:
    """Límites calculados solo con las filas de train (si se indican) y aplicables a todas."""
    x = (serie[train] if train is not None else serie).dropna()
    if metodo == "iqr":
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    if metodo == "zscore":
        # Z robusto (mediana y MAD): con media y desviación los propios outliers las inflan y se
        # esconden (100 normales + 15 valores a 6σ → 0 detectados). Si MAD = 0, desviación típica.
        mediana = x.median()
        escala = 1.4826 * (x - mediana).abs().median() or x.std()
        return float(mediana - UMBRAL_Z_ROBUSTO * escala), float(mediana + UMBRAL_Z_ROBUSTO * escala)
    raise ValueError(f"Método desconocido: {metodo}")


def detectar_outliers(serie: pd.Series, metodo: str, train: pd.Series | None = None) -> pd.Series:
    """Máscara booleana de outliers univariantes (IQR o Z-score)."""
    bajo, alto = limites_outliers(serie, metodo, train)
    return (serie < bajo) | (serie > alto)


def detectar_outliers_isolation_forest(df: pd.DataFrame, columnas: list[str], train: pd.Series | None = None,
                                       contaminacion: float | str = "auto") -> pd.Series:
    """Máscara de outliers multivariantes: se ajusta en train y se evalúa en todas las filas.
    Las filas con nulos no se evalúan (False)."""
    datos = df[columnas].dropna()
    mascara = pd.Series(False, index=df.index)
    entreno = datos if train is None else datos[train.loc[datos.index]]
    if entreno.empty:
        return mascara
    modelo = IsolationForest(contamination=contaminacion, random_state=0).fit(entreno)
    mascara.loc[datos.index] = modelo.predict(datos) == -1
    return mascara


def tratar_outliers(df: pd.DataFrame, columna: str, mascara: pd.Series, accion: str,
                    limites: tuple[float, float] | None = None,
                    train: pd.Series | None = None, es_objetivo: bool = False) -> pd.DataFrame:
    """Aplica la acción que el usuario eligió en la app.

    "eliminar" solo quita filas de train: quitar filas del test sería elegir a mano
    con qué se evalúa el modelo. Recortar y marcar sí se aplican a todo (son transformaciones),
    salvo en el OBJETIVO: recortarlo en test cambiaría las respuestas contra las que se evalúa,
    así que ahí solo se recorta train."""
    df = df.copy()
    if train is not None and (accion == "eliminar" or (es_objetivo and accion == "recortar")):
        mascara = mascara & train
    if accion == "recortar" and es_objetivo and train is not None:
        df.loc[train, columna] = df.loc[train, columna].clip(*limites)
        return df
    if accion == "recortar":
        if limites is None:
            raise ValueError("Recortar necesita límites (no disponible con Isolation Forest)")
        df[columna] = df[columna].clip(*limites)
    elif accion == "eliminar":
        df = df.loc[~mascara]
    elif accion == "marcar":
        df[f"{columna}_outlier"] = mascara
    elif accion != "ignorar":
        raise ValueError(f"Acción desconocida: {accion}")
    return df


# ---------- Nulos ----------
K_MAX = 20            # rango de k que se prueba en la regla del codo
FRACCION_VALIDACION = 0.2
REPETICIONES = 3      # cortes distintos promediados en la curva del codo
TOLERANCIA_CODO = 0.02
MAX_FILAS_CODO = 20_000
MIN_CONOCIDOS_KNN = 50  # con menos, la curva del codo es ruido: se usa mediana / moda


def _es_numerica(serie: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)


def plan_nulos(df: pd.DataFrame, excluir: list[str] = (), train: pd.Series | None = None) -> pd.DataFrame:
    """Para cada columna con nulos: porcentaje y estrategia según el umbral del 6 %.

    < 6 %  → media / mediana (numérica) o moda (categórica)
    >= 6 % → KNN: regresor en numéricas, clasificador (voto de vecinos) en categóricas,
             para no concentrar todos los huecos en una sola categoría.
    """
    filas = []
    train = train if train is not None else pd.Series(True, index=df.index)
    for col in df.columns:
        if col in excluir:  # el objetivo nunca se imputa: sus nulos se descartan en la Fase 3
            continue
        pct = df[col].isna().mean()
        if pct == 0:
            continue
        # discretas (0/1, 1-5) se imputan como categóricas para no inventar valores como 0.5 o 2.98
        numerica = _es_numerica(df[col]) and not es_discreta(df.loc[train, col])
        if df.loc[train, col].isna().all():
            estrategia = "descartar"  # sin ningún valor en train no hay nada de lo que aprender
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            estrategia = "no_imputar"  # una fecha inventada no aporta; la Fase 3 la trata como nula
        elif pct < UMBRAL_NULOS:
            estrategia = _estadistico_simple(df.loc[train, col]) if numerica else "moda"
        else:
            estrategia = "knn_regresion" if numerica else "knn_clasificacion"
        filas.append({"columna": col, "pct_nulos": round(pct * 100, 2), "estrategia": estrategia})
    return pd.DataFrame(filas, columns=["columna", "pct_nulos", "estrategia"])


def _estadistico_simple(serie: pd.Series) -> str:
    """Media si es simétrica; mediana si está sesgada."""
    return "media" if abs(serie.skew()) < 0.5 else "mediana"


def _matriz_features(df: pd.DataFrame, col: str, train: pd.Series, excluir: list[str],
                     y_conocida: pd.Series, numerica: bool) -> pd.DataFrame:
    """Resto de columnas como features para medir distancias (sin la columna a imputar ni las
    excluidas, p. ej. el objetivo). Todo se ajusta solo con train:
    - numéricas: mediana provisional para sus nulos + estandarizado
    - categóricas con ≤ 15 categorías: one-hot
    - categóricas con más: target encoding respecto a la columna que se imputa (cross-fitting);
      KNN mide distancias, así que unas etiquetas 0..n inventarían un orden (regla de codificación)
    - tipo ID: fuera (no hay vecindad útil en un identificador)"""
    otras = df.drop(columns=[col, *[c for c in excluir if c in df]])
    otras = otras.loc[:, otras[train].notna().any()]  # columnas sin datos en train no miden nada
    num = [c for c in otras.columns if _es_numerica(otras[c])]
    cat = [c for c in otras.columns if c not in num and not pd.api.types.is_datetime64_any_dtype(otras[c])]
    plan = cod.plan_categoricas(otras[train], cat)
    partes = []
    if num:
        x = otras[num].fillna(otras.loc[train, num].median())
        escala = StandardScaler().fit(x[train])
        partes.append(pd.DataFrame(escala.transform(x), columns=num, index=df.index))
    if onehot := [c for c in cat if plan[c] == "onehot"]:
        dummies = pd.get_dummies(otras[onehot].astype("string"), dtype=float)
        partes.append(dummies.loc[:, dummies[train].any()])  # solo categorías vistas en train
    if alta := [c for c in cat if plan[c] == "alta"]:
        x = otras[alta].astype("string").fillna("__nulo__")
        te = TargetEncoder(target_type="continuous" if numerica else "auto", random_state=0)
        conocidas = y_conocida.index
        ajustado = te.fit_transform(x.loc[conocidas], y_conocida)  # cross-fitting en las conocidas
        columnas = [f"te_{i}" for i in range(ajustado.shape[1])]
        codificado = pd.DataFrame(te.transform(x), index=df.index, columns=columnas)
        codificado.loc[conocidas] = ajustado
        partes.append(pd.DataFrame(StandardScaler().fit_transform(codificado), index=df.index,
                                   columns=columnas))
    return pd.concat(partes, axis=1) if partes else pd.DataFrame(index=df.index)


def _punto_codo(ks: list[int], errores: list[float]) -> int:
    """Regla del codo: el punto más alejado de la recta que une el primero y el último.

    Se aplica sobre el mínimo acumulado del error: si a partir de cierto k el error sube,
    esos k no cuentan como mejora y el codo no puede caer ahí. Si la curva es casi plana
    (mejora < 2 %), cualquier k vale lo mismo: se toma el menor k a esa distancia del mínimo."""
    x = np.asarray(ks, dtype=float)
    y = np.minimum.accumulate(np.asarray(errores, dtype=float))
    if len(x) < 3 or np.ptp(y) < TOLERANCIA_CODO:
        cerca = np.asarray(errores) <= np.min(errores) + TOLERANCIA_CODO
        return int(x[np.argmax(cerca)])
    xn, yn = (x - x.min()) / np.ptp(x), (y - y.min()) / np.ptp(y)
    a, b = np.array([xn[0], yn[0]]), np.array([xn[-1], yn[-1]])
    v = b - a
    d = np.abs(v[0] * (yn - a[1]) - v[1] * (xn - a[0])) / np.linalg.norm(v)
    return int(x[np.argmax(d)])


def elegir_k_codo(X: pd.DataFrame, y: pd.Series, numerica: bool) -> dict:
    """Oculta un 20 % de valores conocidos, prueba k = 1..K_MAX y mide el error de imputarlos.

    - Se repite con REPETICIONES cortes distintos y se promedia: con un solo corte el k elegido
      saltaba de 3 a 7 según la semilla.
    - Los vecinos se buscan una sola vez (con K_MAX) y de ahí salen todos los k: 20 veces más rápido.
    - Con muchas filas se submuestrea (la curva apenas cambia y el tiempo sí).
    Error: RMSE normalizado (numérica) o tasa de fallo (categórica)."""
    Xv, yv = X.to_numpy(dtype=float), y.to_numpy()
    if len(Xv) > MAX_FILAS_CODO:
        idx = np.random.default_rng(0).choice(len(Xv), MAX_FILAS_CODO, replace=False)
        Xv, yv = Xv[idx], yv[idx]
    k_max = min(K_MAX, int(len(Xv) * (1 - FRACCION_VALIDACION)))
    ks = list(range(1, k_max + 1))
    curvas = []
    for rep in range(REPETICIONES):
        X_tr, X_val, y_tr, y_val = train_test_split(Xv, yv, test_size=FRACCION_VALIDACION, random_state=rep)
        _, vecinos = NearestNeighbors(n_neighbors=k_max).fit(X_tr).kneighbors(X_val)
        etiquetas = y_tr[vecinos]  # (n_val, k_max): valor de cada vecino, del más cercano al más lejano
        curva = []
        for k in ks:
            if numerica:
                pred = etiquetas[:, :k].mean(axis=1)
                curva.append(float(np.sqrt(np.mean((pred - y_val) ** 2)) / (np.std(yv) or 1)))
            else:
                pred = np.array([np.bincount(fila).argmax() for fila in etiquetas[:, :k].astype(int)])
                curva.append(float(np.mean(pred != y_val)))
        curvas.append(curva)
    errores = np.mean(curvas, axis=0).tolist()
    return {"k": _punto_codo(ks, errores), "ks": ks, "errores": errores, "repeticiones": REPETICIONES}


def imputar_knn(df: pd.DataFrame, col: str, train: pd.Series, excluir: list[str]) -> tuple[pd.Series, dict]:
    """El KNN se entrena con las filas de train que tienen el valor (copia limpia de train)
    y rellena los nulos de TODAS las filas, también las de test, sin haberlas visto."""
    numerica = _es_numerica(df[col]) and not es_discreta(df.loc[train, col])
    nulos = df[col].isna()
    conocidos_train = train & ~nulos
    if numerica:
        y, decodificar = df.loc[conocidos_train, col], None
    else:
        # se codifica cada categoría con un entero y se decodifica al final: así se conserva
        # el tipo original (bool, int, str) en vez de mezclar True con 'True'
        codigos, decodificar = pd.factorize(df.loc[conocidos_train, col])
        y = pd.Series(codigos, index=df.index[conocidos_train])
    X = _matriz_features(df, col, train, excluir, y, numerica) if conocidos_train.sum() else pd.DataFrame()
    if X.shape[1] == 0 or conocidos_train.sum() < MIN_CONOCIDOS_KNN:
        # sin features o pocos datos: no hay vecindad fiable
        relleno = df.loc[train, col].median() if numerica else df.loc[train, col].mode().iloc[0]
        return df[col].fillna(relleno), {"fallback": "mediana" if numerica else "moda",
                                         "motivo": "sin features" if X.shape[1] == 0 else
                                         f"menos de {MIN_CONOCIDOS_KNN} valores conocidos en train"}
    codo = elegir_k_codo(X[conocidos_train], y, numerica)
    modelo = _modelo_knn(numerica, codo["k"]).fit(X[conocidos_train], y)
    pred = modelo.predict(X[nulos])
    serie = df[col].copy()
    serie.loc[nulos] = pred if decodificar is None else decodificar[pred]
    return serie, codo


def _modelo_knn(numerica: bool, k: int):
    return KNeighborsRegressor(n_neighbors=k) if numerica else KNeighborsClassifier(n_neighbors=k)


def imputar_nulos(df: pd.DataFrame, plan: pd.DataFrame, train: pd.Series | None = None,
                  excluir: list[str] = ()) -> tuple[pd.DataFrame, dict]:
    """Rellena según el plan. Todos los valores de relleno (media, mediana, moda, KNN) se
    aprenden SOLO de train y se aplican a train y test. `excluir` (objetivo y partición)
    nunca se usa como feature. Devuelve el df y el detalle por columna para la auditoría."""
    df = df.copy()
    train = train if train is not None else pd.Series(True, index=df.index)
    excluir = list(excluir)
    detalle = {}
    for _, fila in plan.iterrows():
        col, est = fila["columna"], fila["estrategia"]
        base = df.loc[train, col]
        if est == "descartar":
            df = df.drop(columns=col)
            detalle[col] = {"estrategia": est, "motivo": "sin valores en train"}
        elif est == "no_imputar":
            detalle[col] = {"estrategia": est}
        elif est in ("media", "mediana", "moda"):
            valor = {"media": base.mean, "mediana": base.median, "moda": lambda: base.mode().iloc[0]}[est]()
            df[col] = df[col].fillna(valor)
            detalle[col] = {"estrategia": est, "valor": valor}
    # KNN al final, para que use como features las columnas ya reparadas
    for col in plan.loc[plan["estrategia"].str.startswith("knn"), "columna"]:
        df[col], detalle[col] = imputar_knn(df, col, train, excluir)
    return df, detalle
