"""Fase 3: red neuronal (MLP) con Keras 3 sobre PyTorch.

Usa el mismo split 80/20 y los mismos folds que los clásicos para que la comparación sea justa.
Se guarda en formato nativo .keras (no .h5).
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
from sklearn.base import clone  # noqa: E402

from fases import ml  # noqa: E402

EPOCAS_MAX = 200
PACIENCIA = 15
TAM_LOTE = 32


class RedNeuronal:
    """MLP + su preprocesado, con la misma interfaz fit/predict que un Pipeline de sklearn."""

    def __init__(self, tipo: str, prep):
        self.tipo = tipo
        self.prep = prep
        self.modelo: keras.Model | None = None
        self.clases: np.ndarray | None = None
        self.y_media, self.y_std = 0.0, 1.0

    def _construir(self, n_entradas: int) -> keras.Model:
        keras.utils.set_random_seed(ml.SEMILLA)
        capas = [keras.Input((n_entradas,)),
                 keras.layers.Dense(64, activation="relu"), keras.layers.Dropout(0.2),
                 keras.layers.Dense(32, activation="relu"), keras.layers.Dropout(0.2)]
        if self.tipo == "regresion":
            capas.append(keras.layers.Dense(1))
            perdida = "mse"
        else:
            capas.append(keras.layers.Dense(len(self.clases), activation="softmax"))
            perdida = "sparse_categorical_crossentropy"
        modelo = keras.Sequential(capas)
        modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss=perdida)
        return modelo

    def _y(self, y: pd.Series) -> np.ndarray:
        if self.tipo == "regresion":
            return ((y.to_numpy(dtype=float) - self.y_media) / self.y_std).astype("float32")
        return np.searchsorted(self.clases, y.to_numpy())

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RedNeuronal":
        self.prep = clone(self.prep)
        Xp = self.prep.fit_transform(X).astype("float32")
        if self.tipo == "regresion":
            self.y_media, self.y_std = float(y.mean()), float(y.std() or 1.0)
        else:
            self.clases = np.unique(y.to_numpy())
        self.modelo = self._construir(Xp.shape[1])
        self.modelo.fit(Xp, self._y(y), epochs=EPOCAS_MAX, batch_size=TAM_LOTE, validation_split=0.2,
                        callbacks=[keras.callbacks.EarlyStopping(patience=PACIENCIA,
                                                                 restore_best_weights=True)],
                        verbose=0)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        salida = self.modelo.predict(self.prep.transform(X).astype("float32"), verbose=0)
        if self.tipo == "regresion":
            return salida.ravel().astype("float64") * self.y_std + self.y_media  # float32 pierde precisión
        return self.clases[salida.argmax(axis=1)]

    # --- persistencia: .keras para la red, joblib para el preprocesado ---
    def guardar(self, carpeta: Path, nombre: str = "red_neuronal") -> dict:
        carpeta.mkdir(parents=True, exist_ok=True)
        ruta_red = carpeta / f"{nombre}.keras"
        ruta_prep = carpeta / f"{nombre}_prep.joblib"
        self.modelo.save(ruta_red)
        joblib.dump({"tipo": self.tipo, "prep": self.prep, "clases": self.clases,
                     "y_media": self.y_media, "y_std": self.y_std}, ruta_prep)
        return {"red": str(ruta_red), "preprocesado": str(ruta_prep)}

    @classmethod
    def cargar(cls, carpeta: Path, nombre: str = "red_neuronal") -> "RedNeuronal":
        meta = joblib.load(carpeta / f"{nombre}_prep.joblib")
        red = cls(meta["tipo"], meta["prep"])
        red.clases, red.y_media, red.y_std = meta["clases"], meta["y_media"], meta["y_std"]
        red.modelo = keras.models.load_model(carpeta / f"{nombre}.keras")
        return red


def evaluar_red(X_tr: pd.DataFrame, y_tr: pd.Series, tipo: str, cv) -> tuple[dict, RedNeuronal]:
    """CV con los mismos folds que los clásicos."""
    scores, error = [], None
    try:
        for idx_tr, idx_val in cv.split(X_tr, y_tr):
            red = RedNeuronal(tipo, ml.preprocesador(X_tr)).fit(X_tr.iloc[idx_tr], y_tr.iloc[idx_tr])
            scores.append(ml.puntuar(tipo, y_tr.iloc[idx_val], red.predict(X_tr.iloc[idx_val])))
    except Exception as e:  # noqa: BLE001 - se informa en la tabla en vez de romper el entrenamiento
        scores, error = [], str(e)[:200]
    fila = {"modelo": "Red neuronal (Keras)", "familia": "red neuronal",
            "cv_media": float(np.mean(scores)) if scores else np.nan,
            "cv_std": float(np.std(scores)) if scores else np.nan, "error": error}
    return fila, RedNeuronal(tipo, ml.preprocesador(X_tr))
