# Fase 2 · EDA

UI: `app.py:fase_eda`. Lógica: `fases/eda.py`. Es solo lectura: no cambia los datos ni registra pasos.

- Usa `ss.df` sin `__particion`. Si hay cambios sin guardar avisa (`aviso_sin_guardar(bloquear=False)`) pero deja ver.
- `eda.resumen`: tipo, nº de nulos y nº de únicos por columna.
- `eda.tipos_variables` clasifica en `numericas`, `categoricas`, `booleanas`, `fechas` (bool se comprueba antes que numérico).
- Un expander por tipo con `eda.grafico(df, col)`:

| Tipo | Gráfico |
|---|---|
| Numérica | `grafico_numerica`: histograma + boxplot marginal |
| Fecha | `grafico_fecha`: registros por mes |
| Resto | `grafico_categorica`: barras de las 20 categorías más frecuentes |

- Con >1 numérica: `eda.grafico_correlacion` (Pearson, escala RdBu −1..1).

Para añadir un gráfico: función en `fases/eda.py` que devuelva un `go.Figure` y llamada en `app.py:fase_eda`.
