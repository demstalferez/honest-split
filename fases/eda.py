"""Fase 2: EDA. Clasifica variables por tipo y genera gráficos Plotly."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def tipos_variables(df: pd.DataFrame) -> dict[str, list[str]]:
    tipos = {"numericas": [], "categoricas": [], "booleanas": [], "fechas": []}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            tipos["booleanas"].append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            tipos["fechas"].append(col)
        elif pd.api.types.is_numeric_dtype(s):
            tipos["numericas"].append(col)
        else:
            tipos["categoricas"].append(col)
    return tipos


def resumen(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "tipo": df.dtypes.astype(str),
        "nulos": df.isna().sum(),
        "unicos": df.nunique(),
    })


def grafico_numerica(df: pd.DataFrame, col: str) -> go.Figure:
    return px.histogram(df, x=col, marginal="box", title=col)


def grafico_categorica(df: pd.DataFrame, col: str, top: int = 20) -> go.Figure:
    conteo = df[col].astype(str).value_counts().head(top).reset_index()
    conteo.columns = [col, "frecuencia"]
    return px.bar(conteo, x=col, y="frecuencia", title=col)


def grafico_fecha(df: pd.DataFrame, col: str) -> go.Figure:
    serie = df[col].dropna().dt.to_period("M").astype(str).value_counts().sort_index()
    return px.line(x=serie.index, y=serie.values, labels={"x": col, "y": "registros"}, title=col)


def grafico_correlacion(df: pd.DataFrame, columnas: list[str]) -> go.Figure:
    return px.imshow(df[columnas].corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                     zmin=-1, zmax=1, title="Correlación")


def grafico(df: pd.DataFrame, col: str) -> go.Figure:
    tipos = tipos_variables(df[[col]])
    if tipos["numericas"]:
        return grafico_numerica(df, col)
    if tipos["fechas"]:
        return grafico_fecha(df, col)
    return grafico_categorica(df, col)
