# Forecasting

UI: `app.py:ml_forecasting`. Lógica: `fases/forecasting.py`. Disponible si el objetivo es numérico (no bool) y hay una columna datetime.

## Construcción de la serie (`fc.preparar_serie`)

1. **Columna de fecha**: la del corte temporal de la Fase 1; si el corte fue aleatorio se elige aquí y la app **avisa** de que la imputación pudo usar información del tramo final.
2. **Fechas repetidas** (`fc.fechas_repetidas`): el usuario elige *sumar* (ventas, unidades), *promediar* (precios, temperaturas) o *filtrar una sola serie* (columna categórica ≤200 valores + valor).
3. **Frecuencia** (`fc.detectar_frecuencia`): `pd.infer_freq`; si falla (basta un hueco), se prueba cada candidata (`h, B, D, W-*, MS, ME, QS, QE, YS, YE`) y gana la que cubre ≥90 % de las fechas reales con relleno ≥50 % y mayor relleno. Evita el "31D" en datos mensuales con huecos.
4. Sin frecuencia → **remuestreo** a la más fina de `h, D, W-SUN, MS, QS, YS` que deje ≥50 % lleno. Con suma, intervalo vacío = 0.
5. Huecos → interpolación lineal; se informa `% interpolado` y hueco máximo (aviso si >20 %).
6. Más de 10 000 puntos → últimos 10 000. Zonas horarias → UTC sin zona.
7. `fc.validar_serie`: ≥12 puntos y no constante.

`fc.info_frecuencia` da (periodo estacional, horizonte por defecto): horaria (24, 48), diaria (7, 30), semanal (52, 12), mensual (12, 12), trimestral (4, 8), anual (1, 5), laborable (5, 20). Horizonte con slider 1..max(4·defecto, 10).

## Modelos (`fc.evaluar`)

Test = **último 20 % de la serie** (`fc.TEST_SIZE`), sin mezclar pasado y futuro.

| Modelo | Detalle |
|---|---|
| ARIMA / SARIMA | `fc.detectar_estacionalidad` sobre train: fuerza STL ≥0.6 **y** ACF en el lag del periodo ≥0.3 → SARIMA (si periodo ≤24, si no ARIMA). `pm.auto_arima` por AIC, stepwise; d por ADF limitado a 1 si <50 puntos (d=2 extrapola parábolas); D por `nsdiffs` |
| NeuralProphet | `set_random_seed(0)`; logs/checkpoints de Lightning a un directorio temporal (no ensucia el cwd) |
| Naive (último valor) | Referencia, nunca gana |
| Naive estacional | Referencia: repite el último ciclo |

- Un modelo que falla queda en la tabla con su error; si fallan ambos, error claro.
- Gana el de menor RMSE entre los no-referencia; aviso si no mejora la mejor referencia ≥5 % (`MARGEN_REFERENCIA`).
- `fc.reentrenar_y_predecir`: el ganador se reajusta con **toda** la serie y predice el horizonte.
- `fc.guardar_modelo`: `neuralprophet.np` o `arima.joblib` / `sarima.joblib`.
- Tabla de predicciones: `fecha, real, prediccion, tramo` (`test` / `futuro`).
- La `clave_resultado` incluye objetivo, fecha, agregación, filtro y horizonte.

## Ojo

El corte de test del forecasting (último 20 % de los puntos de la serie regular) **no es** el `__particion` de la Fase 1 (último 20 % de las filas por fecha). Con fechas repetidas o huecos pueden no coincidir exactamente.
