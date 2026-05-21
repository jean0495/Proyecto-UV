import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
import os


OUTPUT_DIR = "modelo"
MODEL_FILENAME = "best_iris_classifier.pkl"
MODEL_PATH = os.path.join(OUTPUT_DIR, MODEL_FILENAME)


def load_and_prepare_data():
    """Carga los datos de Iris y los convierte en un DataFrame."""
    iris = load_iris(as_frame=True)

    X = iris.data
    y = iris.target

    # Renombrar las columnas para que coincidan con la aplicación
    X.columns = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]

    print("Datos de Iris cargados correctamente.")
    return X, y


def train_and_save_pipeline(X_data, y_data):
    """Crea un pipeline de preprocesamiento y entrenamiento, y lo guarda."""

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])

    print("Entrenando el modelo...")
    pipeline.fit(X_data, y_data)
    print("Entrenamiento completado.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\n✅ Modelo guardado exitosamente en: {MODEL_PATH}")
    return pipeline


if __name__ == "__main__":
    # 1. Cargar datos
    X, y = load_and_prepare_data()

    # 2. Dividir los datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Datos divididos: Entrenamiento={len(X_train)}, Prueba={len(X_test)}")

    trained_pipeline = train_and_save_pipeline(X_train, y_train)

    print("\n--- Evaluación del Modelo ---")

    y_pred = trained_pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Precisión del modelo en el conjunto de prueba: {accuracy:.4f}")

    # Verificación rápida cargando el modelo desde disco
    try:
        loaded_model = joblib.load(MODEL_PATH)
        sample_data = pd.DataFrame(
            [
                {
                    "sepal length (cm)": 5.1,
                    "sepal width (cm)": 3.5,
                    "petal length (cm)": 1.4,
                    "petal width (cm)": 0.2,
                }
            ]
        )
        prediction = loaded_model.predict(sample_data)[0]
        print(f"\nTest de Predicción (5.1, 3.5, 1.4, 0.2): Clase {prediction}")
    except Exception as e:
        print(f"Error en la verificación del modelo: {e}")