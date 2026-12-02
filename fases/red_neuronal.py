"""Fase 3: red neuronal (MLP) con Keras 3 sobre PyTorch.

Usa el mismo corte train/test y los mismos folds que los clásicos para que la comparación sea justa.
Se guarda en formato nativo .keras (no .h5).

Early stopping (revisado):
1. Se aparta un 20 % de validación BARAJADO y, en clasificación, ESTRATIFICADO (Keras con
   validation_split cogía las últimas filas sin barajar: datos ordenados o una clase rara podían
   quedar fuera de la validación).
2. Se para cuando val_loss no mejora al menos MIN_DELTA durante PACIENCIA épocas (sin min_delta,
   cualquier mejora mínima por ruido reiniciaba la cuenta); a mitad de camino se baja la tasa de
   aprendizaje (ReduceLROnPlateau) antes de rendirse.
3. Con la mejor época encontrada se reentrena con el 100 % de los datos (antes la red se quedaba
   para siempre sin ese 20 %: entrenaba con el 64 % frente al 80 % de los clásicos).
"""
import os

# Se fuerza (no setdefault): un KERAS_BACKEND=tensorflow del entorno o ~/.keras/keras.json
# haría fallar el import, porque TensorFlow no está instalado.
os.environ["KERAS_BACKEND"] = "torch"  # antes de importar keras

from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

from fases import ml  # noqa: E402
from core.auditoria import ruta_relativa  # noqa: E402
from fases import transformaciones as tr  # noqa: E402

# Un MLP pequeño no gana nada con muchos hilos: solo añaden sobrecarga
torch.set_num_threads(min(4, os.cpu_count() or 1))

EPOCAS_MAX = 300
PACIENCIA = 20
PACIENCIA_LR = 7
MIN_DELTA = 1e-4
EPOCA_INICIO = 5          # las primeras épocas son ruidosas: no cuentan para parar
FRACCION_VALIDACION = 0.2
MIN_FILAS = 50            # con menos, la validación interna es puro ruido: la red no se entrena


def tam_lote(n: int) -> int:
    """Lotes de 32 con pocos datos, hasta 512 con muchos (≈10× más rápido con 10.000 filas)."""
    return int(np.clip(n // 50, 32, 512))


class RedNeuronal:
    """MLP + su preprocesado, con la misma interfaz fit/predict que un Pipeline de sklearn."""

    def __init__(self, tipo: str, prep, transf_y: str | None = None):
        self.tipo = tipo
        self.prep = prep
        self.transf_y = transf_y if tipo == "regresion" else None
        self.ajuste_y = None
        self.smearing = 1.0
        self.modelo: keras.Model | None = None
        self.clases: np.ndarray | None = None
        self.y_media, self.y_std = 0.0, 1.0
        self.historia: dict = {}

    def _construir(self, n_entradas: int) -> keras.Model:
        keras.utils.set_random_seed(ml.SEMILLA)
        ancho = int(np.clip(2 * n_entradas, 16, 128))  # según el nº de features, no fijo
        capas = [keras.Input((n_entradas,)),
                 keras.layers.Dense(ancho, activation="relu"), keras.layers.Dropout(0.2),
                 keras.layers.Dense(max(8, ancho // 2), activation="relu"), keras.layers.Dropout(0.2)]
        if self.tipo == "regresion":
            capas.append(keras.layers.Dense(1))
            perdida = "mse"
        else:
            capas.append(keras.layers.Dense(len(self.clases), activation="softmax"))
            perdida = "sparse_categorical_crossentropy"
        modelo = keras.Sequential(capas)
        modelo.compile(optimizer=keras.optimizers.AdamW(1e-3, weight_decay=1e-4), loss=perdida)
        return modelo

    def _y(self, y: pd.Series) -> np.ndarray:
        if self.tipo == "regresion":
            yt, _ = tr.aplicar_y(y.to_numpy(dtype=float), self.transf_y, self.ajuste_y)
            return ((yt - self.y_media) / self.y_std).astype("float32")
        return np.searchsorted(self.clases, y.to_numpy())

    def _pesos_clase(self, y_cod: np.ndarray) -> dict | None:
        """Pesos por clase (desbalanceo): sin ellos la red tiende a predecir la mayoritaria."""
        if self.tipo == "regresion":
            return None
        presentes = np.unique(y_cod)
        pesos = compute_class_weight("balanced", classes=presentes, y=y_cod)
        return {int(c): float(p) for c, p in zip(presentes, pesos)}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RedNeuronal":
        if len(X) < MIN_FILAS:
            raise ValueError(f"solo {len(X)} filas; la red necesita al menos {MIN_FILAS}")
        self.prep = clone(self.prep)
        Xp = self.prep.fit_transform(X, y).astype("float32")
        if self.tipo == "regresion":
            yt, self.ajuste_y = tr.aplicar_y(y.to_numpy(dtype=float), self.transf_y)
            self.y_media, self.y_std = float(yt.mean()), float(yt.std() or 1.0)
        else:
            self.clases = np.unique(y.to_numpy())
        y_cod = self._y(y)
        lote = tam_lote(len(Xp))

        # 1-2. Buscar la mejor época con una validación barajada (y estratificada si se puede)
        estrat = y_cod if self.tipo != "regresion" and np.bincount(y_cod).min() >= 2 else None
        X_a, X_v, y_a, y_v = train_test_split(Xp, y_cod, test_size=FRACCION_VALIDACION,
                                              random_state=ml.SEMILLA, stratify=estrat)
        parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA, min_delta=MIN_DELTA,
                                               restore_best_weights=True, start_from_epoch=EPOCA_INICIO)
        bajar_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=PACIENCIA_LR,
                                                     min_lr=1e-5)
        busqueda = self._construir(Xp.shape[1])
        h = busqueda.fit(X_a, y_a, validation_data=(X_v, y_v), epochs=EPOCAS_MAX, batch_size=lote,
                         class_weight=self._pesos_clase(y_a), callbacks=[parada, bajar_lr], verbose=0)
        perdidas = h.history["val_loss"]
        mejor_epoca = int(np.argmin(perdidas)) + 1

        # 3. Reentrenar con todos los datos durante las épocas encontradas
        self.modelo = self._construir(Xp.shape[1])
        self.modelo.fit(Xp, y_cod, epochs=mejor_epoca, batch_size=lote,
                        class_weight=self._pesos_clase(y_cod), verbose=0)
        if self.transf_y == tr.LOG1P:  # corrección de la retransformación (ver tr.RegresorLog)
            yt_pred = self.modelo.predict(Xp, batch_size=1024, verbose=0).ravel() * self.y_std + self.y_media
            yt_real = y_cod * self.y_std + self.y_media
            self.smearing = float(np.mean(np.exp(yt_real - yt_pred)))
        self.historia = {"mejor_epoca": mejor_epoca, "epocas_ejecutadas": len(perdidas),
                         "mejor_val_loss": float(np.min(perdidas)), "lote": lote,
                         "paro_por_early_stopping": len(perdidas) < EPOCAS_MAX}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        salida = self.modelo.predict(self.prep.transform(X).astype("float32"), batch_size=1024, verbose=0)
        if self.tipo == "regresion":
            yt = salida.ravel().astype("float64") * self.y_std + self.y_media  # float32 pierde precisión
            return tr.invertir_y(yt, self.transf_y, self.ajuste_y, self.smearing)
        return self.clases[salida.argmax(axis=1)]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.modelo.predict(self.prep.transform(X).astype("float32"), batch_size=1024, verbose=0)

    @property
    def classes_(self):
        return self.clases

    # --- persistencia: .keras para la red, joblib para el preprocesado ---
    def guardar(self, carpeta: Path, nombre: str = "red_neuronal") -> dict:
        carpeta.mkdir(parents=True, exist_ok=True)
        ruta_red = carpeta / f"{nombre}.keras"
        ruta_prep = carpeta / f"{nombre}_prep.joblib"
        self.modelo.save(ruta_red)
        joblib.dump({"tipo": self.tipo, "prep": self.prep, "clases": self.clases,
                     "y_media": self.y_media, "y_std": self.y_std, "transf_y": self.transf_y,
                     "ajuste_y": self.ajuste_y, "smearing": self.smearing, "historia": self.historia}, ruta_prep)
        return {"red": ruta_relativa(ruta_red), "preprocesado": ruta_relativa(ruta_prep)}

    @classmethod
    def cargar(cls, carpeta: Path, nombre: str = "red_neuronal") -> "RedNeuronal":
        meta = joblib.load(carpeta / f"{nombre}_prep.joblib")
        red = cls(meta["tipo"], meta["prep"], meta.get("transf_y"))
        red.clases, red.y_media, red.y_std = meta["clases"], meta["y_media"], meta["y_std"]
        red.ajuste_y, red.historia = meta.get("ajuste_y"), meta.get("historia", {})
        red.smearing = meta.get("smearing", 1.0)
        red.modelo = keras.models.load_model(carpeta / f"{nombre}.keras")
        return red


def evaluar_red(X_tr: pd.DataFrame, y_tr: pd.Series, tipo: str, cv, transf: dict | None = None,
                progreso=None) -> tuple[dict, RedNeuronal]:
    """CV con los mismos folds que los clásicos."""
    transf = transf or {}

    def nueva():
        return RedNeuronal(tipo, ml.preprocesador(X_tr, transf_X=transf.get("X")), transf.get("y"))

    scores, epocas, error = [], [], None
    try:
        for i, (idx_tr, idx_val) in enumerate(cv.split(X_tr, y_tr)):
            red = nueva().fit(X_tr.iloc[idx_tr], y_tr.iloc[idx_tr])
            scores.append(ml.puntuar(tipo, y_tr.iloc[idx_val], red.predict(X_tr.iloc[idx_val])))
            epocas.append(red.historia["mejor_epoca"])
            if progreso:
                progreso((i + 1) / cv.get_n_splits(), f"Red neuronal · fold {i + 1}/{cv.get_n_splits()}")
    except Exception as e:  # noqa: BLE001 - se informa en la tabla en vez de romper el entrenamiento
        scores, error = [], str(e)[:200]
    fila = {"modelo": "Red neuronal (Keras)", "familia": "red neuronal",
            "cv_media": float(np.mean(scores)) if scores else np.nan,
            "cv_std": float(np.std(scores)) if scores else np.nan, "error": error,
            "mejor_epoca_por_fold": epocas}
    return fila, nueva()
