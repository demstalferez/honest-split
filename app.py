"""App Streamlit: pipeline por fases (Preprocesamiento → EDA → ML).

Ejecutar:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core import db, fuentes
from core.auditoria import Auditoria, ruta_relativa
from fases import eda, ml, particion
from fases import preprocesamiento as pre

st.set_page_config(page_title="Pipeline de datos", layout="wide")
ss = st.session_state

# Streamlit borra el estado de los widgets que no se pintan (al cambiar de fase la selección volvía
# al primer valor). Reasignarlos al inicio de cada ejecución los conserva. Convención: key="w_...".
for _k in [k for k in ss.keys() if str(k).startswith("w_")]:
    ss[_k] = ss[_k]


def opciones_validas(key: str, opciones: list) -> list:
    """Si el valor recordado de un widget ya no es una opción (otra tabla, otras columnas), se olvida."""
    if key in ss and ss[key] not in opciones:
        del ss[key]
    return opciones


def cambiar_datos(nuevo: pd.DataFrame) -> None:
    """Único punto donde cambian los datos activos: sube la versión (invalida resultados de ML
    calculados con datos anteriores) y los marca como no guardados."""
    ss.df = nuevo
    ss.version = ss.get("version", 0) + 1
    ss.sin_guardar = True


def clave_resultado(**extra) -> tuple:
    """Un resultado de ML solo se muestra si coincide experimento, versión de datos y parámetros."""
    return (ss.auditoria.id, ss.get("version", 0), *sorted(extra.items()))


# ---------- Barra lateral ----------
st.sidebar.title("Pipeline")
fase = st.sidebar.radio("Fase", ["1 · Preprocesamiento", "2 · EDA", "3 · Machine Learning", "Auditoría"])

if "auditoria" in ss:
    st.sidebar.caption(f"Tabla: **{ss.tabla}** · experimento `{ss.auditoria.id}`")
    if ss.get("sin_guardar"):
        st.sidebar.warning("Cambios sin guardar en `datos_limpios`")
    elif ss.get("guardado"):
        st.sidebar.success(f"Guardado en `{db.TABLA_LIMPIA}`")


def requiere_datos() -> bool:
    if "df" not in ss:
        st.info("Primero carga una tabla en la Fase 1.")
        return False
    return True


# ---------- Fase 1 ----------
def cargar(tabla: str, origen: dict | None = None) -> None:
    """Nuevo experimento: se limpia todo el estado del anterior (resultados, codos, config).
    `origen`: de dónde se importó la tabla (archivo o BD remota) para la trazabilidad; nunca credenciales."""
    for k in ("config", "codos", "res_sup", "res_fc", "confirmar_carga", "carga_pendiente", "guardado"):
        ss.pop(k, None)
    df = db.leer_tabla(tabla)
    ss.tabla = tabla
    procedencia = {"base_datos": ruta_relativa(db.RUTA_DB), "tabla": tabla}
    if origen:
        procedencia["importado_de"] = origen
    ss.auditoria = Auditoria(nombre=tabla, origen=procedencia)
    cambiar_datos(df)
    ss.auditoria.registrar("preprocesamiento", "carga", {
        "tabla": tabla, "fuente": (origen or {}).get("tipo_fuente", "base_local")}, df=df)


def pedir_carga(tabla: str, origen: dict | None = None) -> None:
    """Carga la tabla, pidiendo antes confirmación si hay trabajo en curso que se descartaría."""
    hay_trabajo = "auditoria" in ss and len(ss.auditoria.pasos) > 1
    if hay_trabajo and not ss.get("confirmar_carga"):
        ss.confirmar_carga = True  # primer clic: pedir confirmación
        ss.carga_pendiente = (tabla, origen)
    else:
        cargar(tabla, origen)


def confirmar_carga_pendiente() -> None:
    if not ss.get("confirmar_carga"):
        return
    tabla, origen = ss.get("carga_pendiente") or (None, None)
    st.warning(f"Cargar **{tabla}** empieza un experimento nuevo y se descarta el trabajo sin guardar de "
               f"**{ss.tabla}** (su JSON de auditoría se conserva).")
    c1, c2 = st.columns(2)
    if c1.button("Sí, descartar y cargar", disabled=tabla is None):
        cargar(tabla, origen)
        st.rerun()
    if c2.button("Cancelar"):
        ss.confirmar_carga = False
        ss.pop("carga_pendiente", None)
        st.rerun()


# --- Origen de los datos: base local, archivo subido o BD remota (lógica en core/fuentes.py) ---
FUENTES = ["Base local", "Subir archivo", "Base de datos remota"]


def carga_base_local() -> None:
    """Comportamiento original: elegir una tabla de data/datos.db."""
    if not db.RUTA_DB.exists():
        st.warning(f"No existe la base de datos en `{db.RUTA_DB}`. Sube un archivo o importa una tabla "
                   "remota para crearla.")
        return
    tablas = [t for t in db.listar_tablas()
              if t != db.TABLA_LIMPIA and not t.startswith(db.PREFIJO_PREDICCIONES)]
    if not tablas:
        st.warning(f"La base de datos `{db.RUTA_DB.name}` no tiene tablas que cargar.")
        return
    tabla = st.selectbox("Tabla de origen", opciones_validas("w_tabla", tablas), key="w_tabla")
    if st.button("Cargar datos", type="primary"):
        pedir_carga(tabla)


def elegir_nombre_tabla(sugerido: str, clave: str) -> tuple[str, bool]:
    """Nombre (saneado) de la tabla local destino y si se reemplaza una existente."""
    escrito = st.text_input("Nombre de la tabla en la base local", value=sugerido,
                            key=f"nombre_{clave}_{sugerido}")
    nombre = fuentes.sanear_nombre(escrito or sugerido)
    if nombre != escrito:
        st.caption(f"Se guardará como `{nombre}`.")
    existentes = db.listar_tablas() if db.RUTA_DB.exists() else []
    if nombre.lower() not in {t.lower() for t in existentes}:
        return nombre, False
    libre = fuentes.nombre_libre(nombre, existentes)
    en_uso = "auditoria" in ss and ss.tabla.lower() == nombre.lower()
    opciones = [f"Crear una tabla nueva: {libre}"] + ([] if en_uso else [f"Reemplazar {nombre}"])
    eleccion = st.radio(f"La tabla `{nombre}` ya existe en la base local", opciones,
                        key=f"colision_{clave}_{nombre}")
    if en_uso:
        st.caption("No se ofrece reemplazarla porque es la tabla del experimento en curso.")
    return (nombre, True) if eleccion.startswith("Reemplazar") else (libre, False)


def importar_y_cargar(df: pd.DataFrame, tabla: str, reemplazar: bool, crear_origen) -> None:
    """Importa a la SQLite local y carga la tabla por el flujo normal (con confirmación si hay
    trabajo en curso). `crear_origen(resultado)` da el origen para la auditoría."""
    try:
        resultado = fuentes.importar(df, tabla, reemplazar)
    except fuentes.ErrorFuente as e:
        st.error(str(e))
        return
    st.success(f"Importadas {resultado['filas']} filas y {len(resultado['columnas'])} columnas "
               f"en la tabla local `{tabla}`.")
    ss.w_tabla = tabla  # queda elegida en «Base local» (ese selectbox no se pinta en esta ejecución)
    pedir_carga(tabla, crear_origen(resultado))


def _cache_sesion(nombre: str, clave: tuple, calcular):
    """Recuerda en la sesión el último resultado de `calcular()` para `clave` (no relee el archivo
    en cada interacción)."""
    guardado = ss.get(nombre)
    if not guardado or guardado[0] != clave:
        ss[nombre] = (clave, calcular())
    return ss[nombre][1]


SEPARADORES_UI = {"Automático": None, "Coma ( , )": ",", "Punto y coma ( ; )": ";",
                  "Tabulador": "\t", "Barra ( | )": "|"}


def carga_archivo() -> None:
    subido = st.file_uploader(f"Archivo (máx. {fuentes.TAMANO_MAXIMO_MB} MB)", type=fuentes.EXTENSIONES,
                              key="archivo_subido")  # sin «w_»: a un file_uploader no se le puede asignar valor
    st.caption("CSV, TSV/TXT (separador y codificación automáticos), Excel (.xlsx, .xls), Parquet o JSON. "
               "Se importa como tabla nueva en la base local y se carga desde ahí.")
    if subido is None:
        return
    contenido = subido.getvalue()
    try:
        tipo = fuentes.tipo_archivo(subido.name)
        hoja = separador = codificacion = None
        if tipo in ("xlsx", "xls"):
            hojas = _cache_sesion("_hojas_archivo", (subido.file_id,),
                                  lambda: fuentes.hojas_excel(subido.name, contenido))
            hoja = st.selectbox("Hoja", opciones_validas("w_hoja", hojas), key="w_hoja")
        elif tipo == "csv":
            c1, c2 = st.columns(2)
            separador = SEPARADORES_UI[c1.selectbox("Separador", list(SEPARADORES_UI), key="w_separador")]
            codificacion = c2.selectbox("Codificación", ["Automática", "utf-8", "cp1252", "latin-1"],
                                        key="w_codificacion")
            codificacion = None if codificacion == "Automática" else codificacion
        df, info = _cache_sesion("_lectura_archivo", (subido.file_id, hoja, separador, codificacion),
                                 lambda: fuentes.leer_archivo(subido.name, contenido, hoja, separador,
                                                              codificacion))
    except fuentes.ErrorFuente as e:
        st.error(str(e))
        return
    detectado = [f"separador {info['separador']!r}" if "separador" in info else "",
                 f"codificación {info['codificacion']}" if "codificacion" in info else "",
                 f"hoja «{info['hoja']}»" if "hoja" in info else "",
                 f"{len(df)} filas · {df.shape[1]} columnas"]
    st.caption(" · ".join(d for d in detectado if d))
    st.dataframe(df.head(fuentes.FILAS_VISTA_PREVIA), width="stretch")
    tabla, reemplazar = elegir_nombre_tabla(fuentes.nombre_sugerido_archivo(subido.name, hoja), "archivo")
    if st.button("Importar y cargar", type="primary", key="btn_importar_archivo"):
        importar_y_cargar(df, tabla, reemplazar,
                          lambda res: fuentes.origen_archivo(subido.name, contenido, info, res))


def valores_secretos() -> dict:
    """Valores por defecto opcionales de la sección [bd_remota] de .streamlit/secrets.toml
    (motor, host, puerto, base_datos, usuario, contrasena, esquema, ssl). Sin archivo: {}."""
    try:
        return dict(st.secrets.get("bd_remota", {}))
    except Exception:
        return {}


def carga_bd_remota() -> None:
    """Conectar (solo lectura) a PostgreSQL o MySQL/MariaDB, elegir tabla o vista, previsualizar e importar.
    La contraseña solo vive en el campo del formulario (sin key «w_»): no se guarda en ningún otro sitio."""
    defecto = valores_secretos()
    for campo in ("motor", "host", "base_datos", "usuario", "esquema", "ssl"):
        if campo in defecto and f"w_bd_{campo}" not in ss:
            ss[f"w_bd_{campo}"] = defecto[campo]
    motor = st.selectbox("Motor", opciones_validas("w_bd_motor", list(fuentes.MOTORES)), key="w_bd_motor",
                         format_func=lambda m: fuentes.MOTORES[m]["nombre"])
    clave_puerto = f"w_bd_puerto_{motor}"
    if clave_puerto not in ss:
        puerto = defecto.get("puerto") if defecto.get("motor", motor) == motor else None
        ss[clave_puerto] = int(puerto or fuentes.MOTORES[motor]["puerto"])
    with st.form("form_bd_remota"):
        c1, c2 = st.columns([3, 1])
        host = c1.text_input("Host o IP", key="w_bd_host")
        puerto = c2.number_input("Puerto", min_value=1, max_value=65535, step=1, key=clave_puerto)
        c1, c2 = st.columns(2)
        base = c1.text_input("Base de datos", key="w_bd_base_datos")
        esquema = c2.text_input("Esquema (opcional)", key="w_bd_esquema",
                                placeholder="public" if motor == "postgresql" else "la propia base de datos")
        c1, c2 = st.columns(2)
        usuario = c1.text_input("Usuario", key="w_bd_usuario")
        contrasena = c2.text_input("Contraseña", type="password", value=str(defecto.get("contrasena", "")))
        ssl_ = st.checkbox("Exigir SSL", key="w_bd_ssl")
        enviado = st.form_submit_button("Conectar y listar tablas")
    st.caption(f"Solo lectura. Tiempo máximo de conexión: {fuentes.TIMEOUT_CONEXION_S} s. "
               "Las credenciales no se guardan en disco ni en la auditoría.")
    try:
        cfg = fuentes.Conexion(motor, host, int(puerto), base, usuario, contrasena,
                               esquema.strip() or None, ssl_)
    except fuentes.ErrorFuente as e:
        if enviado:
            st.error(str(e))
        return
    firma = (*cfg.describir().items(), cfg.usuario)  # identifica la conexión sin la contraseña
    if enviado:
        with st.spinner("Conectando…"):
            try:
                ss.bd_tablas = (firma, fuentes.listar_tablas_remotas(cfg))
            except fuentes.ErrorFuente as e:
                ss.pop("bd_tablas", None)
                st.error(str(e))
                return
    if ss.get("bd_tablas", (None,))[0] != firma:
        return
    tablas = ss.bd_tablas[1]
    if not tablas:
        st.warning("No hay tablas ni vistas visibles para este usuario en ese esquema.")
        return
    etiquetas = {f"{t['nombre']} ({t['tipo']})": t["nombre"] for t in tablas}
    elegida = st.selectbox(f"Tabla o vista ({len(tablas)})", opciones_validas("w_bd_tabla", list(etiquetas)),
                           key="w_bd_tabla")
    tabla_remota = etiquetas[elegida]
    if st.button("Vista previa"):
        try:
            ss.bd_previa = (firma, tabla_remota, fuentes.vista_previa(cfg, tabla_remota))
        except fuentes.ErrorFuente as e:
            st.error(str(e))
    previa = ss.get("bd_previa")
    if previa and previa[:2] == (firma, tabla_remota):
        st.dataframe(previa[2], width="stretch")
        st.caption(f"Primeras {len(previa[2])} filas de `{tabla_remota}`.")
    ss.setdefault("w_bd_limite", 100_000)  # valor inicial por session_state (las «w_» se reasignan)
    limite = st.number_input("Máximo de filas a importar (0 = todas)", min_value=0, step=10_000,
                             key="w_bd_limite")
    st.caption("Con límite se importan las primeras filas que devuelva el servidor (sin orden garantizado).")
    tabla, reemplazar = elegir_nombre_tabla(fuentes.nombre_sugerido_remoto(motor, tabla_remota), "bd")
    if st.button("Importar y cargar", type="primary", key="btn_importar_bd"):
        with st.spinner(f"Leyendo `{tabla_remota}`…"):
            try:
                df = fuentes.leer_tabla_remota(cfg, tabla_remota, int(limite) or None)
            except fuentes.ErrorFuente as e:
                st.error(str(e))
                return
        if df.empty:
            st.warning(f"`{tabla_remota}` no tiene filas: no se importa.")
            return
        importar_y_cargar(df, tabla, reemplazar,
                          lambda res: fuentes.origen_remoto(cfg, tabla_remota, int(limite) or None, res))


def fase_preprocesamiento():
    st.header("Fase 1 · Preprocesamiento")

    fuente = st.radio("Origen de los datos", FUENTES, horizontal=True, key="w_fuente")
    {"Base local": carga_base_local, "Subir archivo": carga_archivo,
     "Base de datos remota": carga_bd_remota}[fuente]()
    confirmar_carga_pendiente()
    if not requiere_datos():
        return

    df = ss.df
    st.dataframe(df.head(50), width="stretch")
    st.caption(f"{len(df)} filas · {df.shape[1]} columnas")

    # --- Objetivo y corte train/test (antes de reparar nada) ---
    st.subheader("Objetivo y corte train/test")
    if "config" not in ss:
        st.caption("Se fija antes de reparar los datos: los límites de outliers, las medias y el KNN de "
                   "nulos aprenden solo de train, y el objetivo nunca se usa para reparar otras columnas. "
                   "Así las métricas de la Fase 3 sobre test son honestas.")
        fechas = ml.columnas_fecha(df)
        target = st.selectbox("Variable objetivo", opciones_validas(
            "w_target", [c for c in df.columns if c not in fechas]), key="w_target")
        sin_fecha = "(ninguna: corte aleatorio)"
        col_fecha = st.selectbox("Corte temporal por fecha (para forecasting o datos ordenados en el tiempo)",
                                 [sin_fecha, *fechas])
        if st.button("Fijar objetivo y corte", type="primary"):
            col_fecha = None if col_fecha == sin_fecha else col_fecha
            sug = ml.sugerir_problema(df, target)
            nuevo = df.copy()
            nuevo[particion.COL_PARTICION], detalle = particion.crear_particion(
                df, target, col_fecha, estratificar=sug["sugerencia"] == "clasificacion")
            cambiar_datos(nuevo)
            ss.config = {"target": target, "col_fecha": col_fecha}
            ss.auditoria.registrar("preprocesamiento", "particion", detalle, df=nuevo)
            st.rerun()
        return
    cfg = ss.config
    n_test = int((df[particion.COL_PARTICION] == "test").sum())
    st.write(f"Objetivo: **{cfg['target']}** · corte "
             f"{'temporal por ' + cfg['col_fecha'] if cfg['col_fecha'] else 'aleatorio'} · "
             f"train {len(df) - n_test} / test {n_test} filas")
    train = particion.mascara_train(df)
    # la marca de outliers del objetivo también es información del objetivo: nunca es feature
    excluir = [cfg["target"], f"{cfg['target']}_outlier", particion.COL_PARTICION]

    # --- Outliers ---
    st.subheader("Outliers")
    st.caption("Límites calculados solo con train. «eliminar» solo quita filas de train: el test no se toca.")
    todas_num = [c for c in eda.tipos_variables(df)["numericas"] if c not in excluir[1:]]
    numericas = [c for c in todas_num if pre.apta_para_outliers(df.loc[train, c])]
    if descartadas := [c for c in todas_num if c not in numericas]:
        st.caption(f"Sin análisis de outliers por ser discretas (0/1, escalas, códigos) o constantes: "
                   f"{', '.join(descartadas)}")
    if not numericas:
        st.write("No hay columnas numéricas continuas.")
    else:
        col = st.selectbox("Columna", opciones_validas("w_col_outliers", numericas), key="w_col_outliers")
        dist = pre.comprobar_distribucion(df.loc[train, col])
        st.write(f"Normal: **{dist['normal']}** · p-valor Shapiro: {dist['p_valor']} · "
                 f"asimetría: {dist['asimetria']} → sugerido **{dist['metodo_sugerido'].upper()}**")

        metodos = ["iqr", "zscore", "isolation_forest"]
        metodo = st.radio("Método", metodos, index=metodos.index(dist["metodo_sugerido"]), horizontal=True)
        limites = None
        if metodo == "isolation_forest":
            feats = [c for c in numericas if c != cfg["target"]]
            mascara = pre.detectar_outliers_isolation_forest(df, feats, train)
        else:
            limites = pre.limites_outliers(df[col], metodo, train)
            mascara = pre.detectar_outliers(df[col], metodo, train)
        if limites and limites[0] == limites[1]:
            st.warning("La columna es casi constante (rango intercuartílico 0): cualquier valor distinto "
                       "sale como outlier. Revisa antes de aplicar.")
        st.write(f"Outliers detectados: **{int(mascara.sum())}** "
                 f"({int((mascara & train).sum())} en train)" +
                 (f" · límites: {limites[0]:.3f} – {limites[1]:.3f}" if limites else ""))

        acciones = [a for a in pre.ACCIONES_OUTLIERS if not (a == "recortar" and limites is None)]
        accion = st.radio("Acción", acciones, horizontal=True)
        if st.button("Aplicar a outliers"):
            # Isolation Forest es multivariante: la marca no pertenece a la columna elegida
            columna = "iforest" if metodo == "isolation_forest" else col
            nuevo = pre.tratar_outliers(df, columna, mascara, accion, limites, train,
                                        es_objetivo=columna == cfg["target"])
            eliminadas = df.index.difference(nuevo.index)
            cambiar_datos(nuevo)
            ss.auditoria.registrar("preprocesamiento", "outliers", {
                "columna": columna, "columnas_evaluadas": feats if metodo == "isolation_forest" else [col],
                "distribucion": dist, "metodo": metodo, "limites": limites,
                "n_outliers": int(mascara.sum()), "n_outliers_train": int((mascara & train).sum()),
                "accion": accion, "filas_eliminadas": len(eliminadas),
                "indices_eliminados": eliminadas.tolist()[:1000]}, df=nuevo)
            st.rerun()

    # --- Nulos ---
    st.subheader(f"Nulos (umbral {pre.UMBRAL_NULOS:.0%} por columna)")
    st.caption("Los valores de relleno y el KNN se aprenden solo con train (sin el objetivo) y "
               "rellenan train y test. Los nulos del objetivo no se imputan: esas filas se descartan en la Fase 3.")
    plan = pre.plan_nulos(ss.df, excluir, particion.mascara_train(ss.df))
    if plan.empty:
        st.success("No hay nulos.")
    else:
        st.dataframe(plan, width="stretch")
        if (plan["estrategia"] == "descartar").any():
            st.caption("«descartar»: la columna no tiene ningún valor en train y se eliminará.")
        if st.button("Imputar nulos"):
            with st.spinner("Buscando k por la regla del codo..."):
                nuevo, ss.codos = pre.imputar_nulos(ss.df, plan, particion.mascara_train(ss.df), excluir)
            cambiar_datos(nuevo)
            ss.auditoria.registrar("preprocesamiento", "nulos",
                                   {"plan": plan.to_dict("records"), "detalle": ss.codos}, df=nuevo)
            st.rerun()
    for col, c in ss.get("codos", {}).items():
        if "ks" in c:
            fig = px.line(x=c["ks"], y=c["errores"], markers=True,
                          labels={"x": "k", "y": "error de validación"},
                          title=f"Regla del codo · {col} → k = {c['k']}")
            fig.add_vline(x=c["k"], line_dash="dash")
            st.plotly_chart(fig, width="stretch")
        elif "fallback" in c:
            st.caption(f"{col}: sin vecindad posible, se usó {c['fallback']}")

    # --- Guardar ---
    st.subheader("Resultado final")
    if st.button(f"Guardar en tabla `{db.TABLA_LIMPIA}`", type="primary"):
        guardar()
        st.rerun()
    if ss.get("guardado") and not ss.get("sin_guardar"):
        st.success("Guardado. Listo para EDA y ML.")


def guardar() -> None:
    db.guardar_tabla(ss.df)
    ss.sin_guardar, ss.guardado = False, True
    ss.auditoria.registrar("preprocesamiento", "guardado", {"tabla": db.TABLA_LIMPIA}, df=ss.df)


def aviso_sin_guardar(bloquear: bool) -> bool:
    """El esquema dice que el resultado GUARDADO pasa a EDA y ML. Devuelve True si se puede seguir."""
    if not ss.get("sin_guardar"):
        return True
    st.warning(f"Hay cambios de la Fase 1 sin guardar en `{db.TABLA_LIMPIA}`."
               + (" Guárdalos antes de entrenar para que el modelo use exactamente lo guardado." if bloquear
                  else " Estás viendo los datos en proceso."))
    if st.button("Guardar ahora"):
        guardar()
        st.rerun()
    return not bloquear


# ---------- Fase 2 ----------
def fase_eda():
    st.header("Fase 2 · EDA")
    if not requiere_datos():
        return
    aviso_sin_guardar(bloquear=False)
    df = ss.df.drop(columns=[particion.COL_PARTICION], errors="ignore")
    st.dataframe(eda.resumen(df), width="stretch")

    tipos = eda.tipos_variables(df)
    for nombre, cols in tipos.items():
        if cols:
            with st.expander(f"{nombre.capitalize()} ({len(cols)})", expanded=nombre == "numericas"):
                for c in cols:
                    st.plotly_chart(eda.grafico(df, c), width="stretch")
    if len(tipos["numericas"]) > 1:
        st.plotly_chart(eda.grafico_correlacion(df, tipos["numericas"]), width="stretch")


# ---------- Fase 3 ----------
def fase_ml():
    st.header("Fase 3 · Machine Learning")
    if not requiere_datos():
        return
    df = ss.df
    if "config" not in ss:
        st.info("Primero fija el objetivo y el corte train/test en la Fase 1.")
        return
    if not aviso_sin_guardar(bloquear=True):
        return
    target = ss.config["target"]
    st.write(f"Variable objetivo: **{target}** (fijada en la Fase 1 junto con el corte train/test)")
    sug = ml.sugerir_problema(df.drop(columns=[particion.COL_PARTICION]), target)
    st.write(f"Sugerencia: **{sug['sugerencia']}** ({sug['motivo']})")
    tipo = st.radio("Confirma el tipo de problema", sug["opciones"],
                    index=sug["opciones"].index(sug["sugerencia"]), horizontal=True)
    if tipo == "forecasting":
        ml_forecasting(df, target)
    else:
        ml_supervisado(df, target, tipo, sug)


def fallo(accion: str, e: Exception) -> None:
    """Muestra el error al usuario y lo deja en la auditoría (antes rompía la app sin rastro)."""
    st.error(f"No se pudo completar: {e}")
    ss.auditoria.registrar("ml", "error", {"accion": accion, "tipo": type(e).__name__, "mensaje": str(e)})


def barra_progreso():
    barra = st.progress(0.0)
    return lambda f, nombre: barra.progress(min(f, 1.0), text=f"Entrenando: {nombre}")


def ml_supervisado(df, target, tipo, sug):
    nombre_metrica = ml.metrica(tipo)[0]
    st.caption(f"Test reservado {ml.TEST_SIZE:.0%} · CV {ml.N_FOLDS} folds · "
               f"selección por {nombre_metrica} ({'menor' if ml.mejor_es_menor(tipo) else 'mayor'} es mejor)")
    ss.setdefault("w_incluir_red", True)
    incluir_red = st.checkbox("Incluir red neuronal (Keras)", key="w_incluir_red")
    transf = editor_transformaciones(df, target, tipo)
    clave = clave_resultado(target=target, tipo=tipo, incluir_red=incluir_red, transf=str(transf))

    if st.button("Entrenar y comparar", type="primary"):
        from fases import entrenamiento  # carga Keras/PyTorch solo al entrenar
        ss.auditoria.registrar("ml", "tipo_problema", {"target": target, "sugerido": sug, "confirmado": tipo})
        try:
            with st.spinner("Validación cruzada..."):
                r = entrenamiento.entrenar_supervisado(df, target, tipo, incluir_red, barra_progreso(), transf)
        except Exception as e:  # noqa: BLE001 - se muestra y se audita en vez de romper la app
            fallo("entrenamiento", e)
            return
        carpeta, r["tabla_predicciones"] = ss.auditoria.nuevo_entrenamiento(target)
        r["rutas"] = entrenamiento.guardar_modelo(r["modelo"], carpeta)
        db.guardar_tabla(r["predicciones"], r["tabla_predicciones"])
        r["clave"] = clave
        ss.auditoria.registrar("ml", "entrenamiento", {
            "tipo": tipo, "target": target, "metrica": r["metrica"], "tamanos": r["tamanos"],
            "comparativa_cv": r["tabla"].to_dict("records"), "ganador": r["ganador"],
            "particion": r["particion"], "supera_referencia": r["supera_referencia"],
            "mejora_vs_referencia": r["mejora_vs_referencia"],
            "metricas_test": r["metricas_test"], "modelo_guardado": r["rutas"],
            "codificacion": r["codificacion"], "transformaciones": r["transformaciones"],
            "red_neuronal": r["red"],
            "tabla_predicciones": r["tabla_predicciones"]}, df=df)
        ss.res_sup = r

    r = ss.get("res_sup")
    if not r or r["clave"] != clave:  # resultados de otros datos / parámetros: no se muestran
        return
    st.subheader(f"Ganador: {r['ganador']}")
    if r.get("supera_referencia") is False:
        st.warning(f"El ganador apenas mejora la referencia (dummy): {r['mejora_vs_referencia']:+.1%} en "
                   f"{r['metrica']}. Con estas features el modelo no aporta mucho más que predecir "
                   f"{'la media' if tipo == 'regresion' else 'la clase mayoritaria'}.")
    st.dataframe(r["tabla"].rename(columns={"cv_media": f"{r['metrica']} (CV)", "cv_std": "desv."}),
                 width="stretch")
    metricas = {k: v for k, v in r["metricas_test"].items() if k != "por_clase"}
    st.write(f"**Test ({r['tamanos']['test']} filas, partición {r['particion']}):** " +
             " · ".join(f"{k}: {v:.4f}" for k, v in metricas.items()))
    with st.expander("Cómo se prepararon los datos"):
        for nombre, cols in r["codificacion"].items():
            st.write(f"**{nombre}:** {', '.join(cols)}")
        if t := r["transformaciones"]:
            st.write(f"**Transformadas:** " + ", ".join(f"{c} ({m})" for c, m in t.get("X", {}).items())
                     + (f" · objetivo ({t['y']})" if t.get("y") else ""))
        if h := r.get("red"):
            st.write(f"**Red neuronal:** early stopping en la época {h['mejor_epoca']} de "
                     f"{h['epocas_ejecutadas']} ejecutadas (lote {h['lote']}); reentrenada con todo train.")
    if "por_clase" in r["metricas_test"]:
        por_clase = pd.DataFrame(r["metricas_test"]["por_clase"]).T
        st.dataframe(por_clase.round(3), width="stretch")
    p = r["predicciones"]
    if tipo == "regresion":
        fig = px.scatter(p, x="real", y="prediccion", title="Real vs predicción (test)")
        lo, hi = p[["real", "prediccion"]].min().min(), p[["real", "prediccion"]].max().max()
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line_dash="dash")
    else:
        matriz = pd.crosstab(p["real"], p["prediccion"])
        fig = px.imshow(matriz, text_auto=True, title="Matriz de confusión (test)",
                        labels={"x": "predicción", "y": "real"})
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Modelo: {', '.join(f'`{v}`' for v in r['rutas'].values())} · "
               f"predicciones en la tabla `{r['tabla_predicciones']}`")


def editor_transformaciones(df, target, tipo) -> dict:
    """Transformaciones sugeridas para variables muy asimétricas (calculadas con train);
    el usuario puede desactivarlas. Devuelve {'X': {col: método}, 'y': método o None}."""
    plan = ml.sugerir_transformaciones(df, target, tipo)
    filas = [{"variable": c, "rol": "feature", **d} for c, d in plan["X"].items() if d["sugerida"]]
    if plan["y"] and plan["y"]["sugerida"]:
        filas.insert(0, {"variable": target, "rol": "objetivo", **plan["y"]})
    if not filas:
        return {}
    st.markdown("**Variables muy asimétricas o con mucha dispersión**")
    st.caption("Se proponen log1p (si todos los valores son ≥ 0) o Yeo-Johnson (si hay negativos). "
               "En features solo afecta a lineal, KNN, SVM y red; en el objetivo, el modelo aprende en esa "
               "escala pero las métricas y predicciones vuelven a la original. Desmarca las que no quieras.")
    tabla = pd.DataFrame(filas).assign(aplicar=True)
    editada = st.data_editor(tabla, hide_index=True, width="stretch", key=f"editor_transf_{target}_{tipo}",
                             disabled=["variable", "rol", "asimetria", "ratio_max_min", "sugerida"])
    activas = editada[editada["aplicar"]]
    return {"X": {f["variable"]: f["sugerida"] for _, f in activas.iterrows() if f["rol"] == "feature"},
            "y": next((f["sugerida"] for _, f in activas.iterrows() if f["rol"] == "objetivo"), None)}


def ml_forecasting(df, target):
    from fases import forecasting as fc  # statsmodels/pmdarima solo si se usa
    fechas = ml.columnas_fecha(df.drop(columns=[target]))
    col_fecha = ss.config["col_fecha"] or st.selectbox(
        "Columna de fecha (índice)", opciones_validas("w_col_fecha", fechas), key="w_col_fecha")
    if not ss.config["col_fecha"]:
        st.warning("El corte de la Fase 1 fue aleatorio: la reparación de nulos pudo usar información "
                   "del tramo final de la serie. Para forecasting, fija un corte temporal en la Fase 1.")
    agregacion, filtro = "suma", None
    if repetidas := fc.fechas_repetidas(df, col_fecha, target):
        st.warning(f"Hay {repetidas} filas con una fecha ya repetida (p. ej. varias tiendas o productos por "
                   f"fecha). Elige cómo convertirlas en una sola serie.")
        modo = st.radio("Fechas repetidas", ["sumar (ventas, unidades)", "promediar (precios, temperaturas)",
                                             "filtrar una sola serie"], horizontal=True, key="w_modo_repetidas")
        if modo.startswith("filtrar"):
            cats = [c for c in df.columns if c not in (target, col_fecha, particion.COL_PARTICION)
                    and not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 200]
            if not cats:
                st.info("No hay columnas categóricas por las que filtrar; se suman.")
            else:
                col_f = st.selectbox("Columna", opciones_validas("w_filtro_col", cats), key="w_filtro_col")
                valores = sorted(df[col_f].dropna().unique(), key=str)
                filtro = (col_f, st.selectbox("Valor", opciones_validas("w_filtro_valor", valores),
                                              key="w_filtro_valor"))
        agregacion = "media" if modo.startswith("promediar") else "suma"
    try:
        serie, freq, info_serie = fc.preparar_serie(df, col_fecha, target, agregacion, filtro)
    except ValueError as e:
        st.error(f"No se puede construir la serie: {e}")
        return
    periodo, horizonte_def = fc.info_frecuencia(freq)
    st.caption(f"Frecuencia detectada: **{freq}** · {len(serie)} puntos · periodo estacional {periodo}"
               + (f" · remuestreada a {info_serie['remuestreo']}" if info_serie["remuestreo"] else ""))
    if info_serie["pct_interpolado"] > fc.AVISO_INTERPOLADO:
        st.warning(f"El {info_serie['pct_interpolado']:.0%} de los puntos son interpolados (hueco máximo: "
                   f"{info_serie['max_hueco']} periodos). Las predicciones se apoyan en datos inventados.")
    horizonte = st.slider("Horizonte (periodos a predecir)", 1, max(horizonte_def * 4, 10), horizonte_def)
    clave = clave_resultado(target=target, col_fecha=col_fecha, agregacion=agregacion,
                            filtro=str(filtro), horizonte=horizonte)

    if st.button("Entrenar y predecir", type="primary"):
        ss.auditoria.registrar("ml", "tipo_problema",
                               {"target": target, "confirmado": "forecasting", "fecha": col_fecha})
        prog = barra_progreso()
        try:
            ev = fc.evaluar(serie, freq, prog)
            prog(0.8, f"{ev['ganador']} con toda la serie")
            modelo, futuro = fc.reentrenar_y_predecir(serie, freq, ev["ganador"], ev["estacionalidad"],
                                                      horizonte)
        except Exception as e:  # noqa: BLE001
            fallo("forecasting", e)
            return
        prog(1.0, "listo")
        carpeta, tabla_pred = ss.auditoria.nuevo_entrenamiento(target)
        ruta = fc.guardar_modelo(modelo, ev["ganador"], carpeta)
        test = ev["test"]
        pred_df = pd.concat([
            pd.DataFrame({"fecha": test.index, "real": test.to_numpy(),
                          "prediccion": ev["predicciones_test"][ev["ganador"]], "tramo": "test"}),
            pd.DataFrame({"fecha": futuro.index, "real": np.nan, "prediccion": futuro.to_numpy(),
                          "tramo": "futuro"})])
        db.guardar_tabla(pred_df, tabla_pred)
        ss.auditoria.registrar("ml", "forecasting", {
            "target": target, "fecha": col_fecha, "frecuencia": freq, "puntos": len(serie),
            "serie": info_serie,
            "estacionalidad": ev["estacionalidad"], "n_test": ev["n_test"],
            "comparativa_test": ev["tabla"].to_dict("records"), "ganador": ev["ganador"],
            "supera_referencia": ev["supera_referencia"], "mejora_vs_referencia": ev["mejora_vs_referencia"],
            "horizonte": horizonte, "modelo_guardado": ruta, "tabla_predicciones": tabla_pred}, df=df)
        ss.res_fc = {**ev, "target": target, "serie": serie, "futuro": futuro, "ruta": ruta,
                     "tabla_pred": tabla_pred, "clave": clave}

    r = ss.get("res_fc")
    if not r or r["clave"] != clave:  # otra serie, agregación, horizonte o datos: no se muestra
        return
    e = r["estacionalidad"]
    st.subheader(f"Ganador: {r['ganador']}")
    if not r["supera_referencia"]:
        st.warning(f"El ganador no mejora claramente a la mejor referencia naive "
                   f"({r['mejora_vs_referencia']:+.1%} en RMSE): la serie puede ser difícil de predecir "
                   f"más allá de repetir el último valor o el último ciclo.")
    st.write(f"Estacional: **{e['estacional']}** · fuerza STL {e['fuerza_stl']} · ACF(lag {e['periodo']}) "
             f"{e['acf_periodo']}" + (f" · {e['motivo']}" if e.get("motivo") else ""))
    st.dataframe(r["tabla"], width="stretch")
    fig = px.line(x=r["serie"].index, y=r["serie"].to_numpy(), labels={"x": "fecha", "y": r["target"]},
                  title="Serie, predicción en test y horizonte")
    for nombre, pred in r["predicciones_test"].items():
        fig.add_scatter(x=r["test"].index, y=pred, name=f"{nombre} (test)", line_dash="dot")
    fig.add_scatter(x=r["futuro"].index, y=r["futuro"].to_numpy(), name=f"{r['ganador']} (futuro)")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Modelo: `{r['ruta']}` · predicciones en la tabla `{r['tabla_pred']}`")


# ---------- Auditoría ----------
def ver_auditoria():
    st.header("Memoria del experimento")
    if "auditoria" not in ss:
        st.info("Aún no hay experimento.")
        return
    st.caption(f"Archivo: `{ss.auditoria.ruta}`")
    st.json(ss.auditoria.datos)


{"1 · Preprocesamiento": fase_preprocesamiento, "2 · EDA": fase_eda,
 "3 · Machine Learning": fase_ml, "Auditoría": ver_auditoria}[fase]()
