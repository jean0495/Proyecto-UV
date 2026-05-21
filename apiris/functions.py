import joblib
import pandas as pd
import numpy as np
import os
import sys

SPECIES_MAP = {
    0: "Iris setosa",
    1: "Iris versicolor",
    2: "Iris virginica",
}

model = None


def resource_path(relative_path: str) -> str:
    """Obtiene la ruta absoluta del recurso para PyInstaller.

    Si la aplicación fue empacada con PyInstaller, usa `sys._MEIPASS`.
    En modo desarrollo usa la ruta del archivo actual (`__file__`).
    """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(os.path.dirname(__file__))

    return os.path.join(base_path, relative_path)


def load_model_if_needed():
    """Carga el modelo una sola vez y lo guarda en la variable global `model`."""
    global model
    if model is None:
        model_path = resource_path("modelo/best_iris_classifier.pkl")

        try:
            model = joblib.load(model_path)
            print(f"DEBUG: Modelo cargado exitosamente desde: {model_path}")
        except Exception as e:
            print(f"Error al cargar el modelo: {e}")
            raise RuntimeError(f"El modelo no pudo ser cargado. Error: {e}")

    return model


def predict_species(sepal_length, sepal_width, petal_length, petal_width):
    """Recibe 4 valores de entrada, predice la clase numérica y devuelve el nombre de la especie.

    Parámetros aceptados: valores numéricos o cadenas convertibles a float.
    Devuelve el nombre de la especie o un mensaje de error si falla la carga del modelo.
    """
    try:
        current_model = load_model_if_needed()
    except RuntimeError as e:
        return f"Error: {e}"

    input_data = pd.DataFrame([
        {
            "sepal length (cm)": float(sepal_length),
            "sepal width (cm)": float(sepal_width),
            "petal length (cm)": float(petal_length),
            "petal width (cm)": float(petal_width),
        }
    ])

    prediction_result = current_model.predict(input_data)
    predicted_class_number = int(np.round(prediction_result[0]))

    return SPECIES_MAP.get(predicted_class_number, "Clase desconocida")