from pathlib import Path
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = BASE_DIR / "data" / "processed" / "train.csv"
TEST_FILE = BASE_DIR / "data" / "processed" / "test.csv"

MODELS_DIR = BASE_DIR / "models"
MODEL_FILE = MODELS_DIR / "model.pkl"

MLFLOW_DATABASE = (BASE_DIR / "mlflow.db").resolve()

DEFAULT_TRACKING_URI = (
    f"sqlite:///{MLFLOW_DATABASE.as_posix()}"
)

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    DEFAULT_TRACKING_URI,
)

EXPERIMENT_NAME = "Proyecto_Final_Grado_Docker"

MODEL_ARTIFACT_PATH = "iris_model"

FEATURE_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


# =========================================================
# CARGA DE DATOS
# =========================================================

def load_datasets() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """
    Carga los archivos de entrenamiento y prueba.

    Retorna:
        X_train: variables de entrenamiento.
        X_test: variables de prueba.
        y_train: variable objetivo de entrenamiento.
        y_test: variable objetivo de prueba.
    """

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de entrenamiento: "
            f"{TRAIN_FILE}"
        )

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de prueba: "
            f"{TEST_FILE}"
        )

    train_data = pd.read_csv(TRAIN_FILE)
    test_data = pd.read_csv(TEST_FILE)

    required_columns = set(FEATURE_NAMES + ["species"])

    if set(train_data.columns) != required_columns:
        raise ValueError(
            "Las columnas de train.csv no coinciden "
            "con el contrato esperado."
        )

    if set(test_data.columns) != required_columns:
        raise ValueError(
            "Las columnas de test.csv no coinciden "
            "con el contrato esperado."
        )

    X_train = train_data[FEATURE_NAMES]
    y_train = train_data["species"]

    X_test = test_data[FEATURE_NAMES]
    y_test = test_data["species"]

    return X_train, X_test, y_train, y_test


# =========================================================
# ENTRENAMIENTO
# =========================================================

def train_model() -> None:
    """
    Entrena un modelo Random Forest, registra parámetros,
    métricas, firma, ejemplo de entrada y modelo en MLflow.

    También guarda una copia local en models/model.pkl.
    """

    print("\n" + "=" * 70)
    print("ENTRENAMIENTO DEL MODELO IRIS")
    print("=" * 70)

    print("Cargando datos procesados...")

    X_train, X_test, y_train, y_test = load_datasets()

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Hiperparámetros del modelo.
    n_estimators = 100
    random_state = 42
    test_size = 0.20

    # Configurar MLflow.
    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    print(f"Tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"Experimento: {EXPERIMENT_NAME}")
    print("Iniciando entrenamiento...")

    os.environ.pop("MLFLOW_RUN_ID", None)
    with mlflow.start_run() as active_run:
        # ---------------------------------------------
        # 1. Construcción y entrenamiento
        # ---------------------------------------------

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
        )

        model.fit(
            X_train,
            y_train,
        )

        # ---------------------------------------------
        # 2. Evaluación
        # ---------------------------------------------

        predictions = model.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            predictions,
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
        )

        # ---------------------------------------------
        # 3. Registro de parámetros
        # ---------------------------------------------

        mlflow.log_param(
            "algorithm",
            "RandomForestClassifier",
        )

        mlflow.log_param(
            "n_estimators",
            n_estimators,
        )

        mlflow.log_param(
            "random_state",
            random_state,
        )

        mlflow.log_param(
            "test_size",
            test_size,
        )

        mlflow.log_param(
            "training_records",
            len(X_train),
        )

        mlflow.log_param(
            "test_records",
            len(X_test),
        )

        mlflow.log_param(
            "number_of_features",
            len(FEATURE_NAMES),
        )

        # ---------------------------------------------
        # 4. Registro de métricas
        # ---------------------------------------------

        mlflow.log_metric(
            "accuracy",
            accuracy,
        )

        mlflow.log_metric(
            "f1_score",
            f1,
        )

        # ---------------------------------------------
        # 5. Firma del modelo
        # ---------------------------------------------

        signature = infer_signature(
            X_test,
            predictions,
        )

        # Ejemplo de entrada válido.
        input_example = X_test.iloc[[0]].copy()

        # ---------------------------------------------
        # 6. Registro del modelo en MLflow
        # ---------------------------------------------

        model_info = mlflow.sklearn.log_model(
            sk_model=model,

            # Se mantiene artifact_path para poder cargar:
            # runs:/RUN_ID/iris_model
            artifact_path=MODEL_ARTIFACT_PATH,

            signature=signature,
            input_example=input_example,
        )

        # ---------------------------------------------
        # 7. Copia local del modelo
        # ---------------------------------------------

        joblib.dump(
            model,
            MODEL_FILE,
        )

        # ---------------------------------------------
        # 8. Identificadores del entrenamiento
        # ---------------------------------------------

        run_id = active_run.info.run_id

        model_uri = (
            f"runs:/{run_id}/"
            f"{MODEL_ARTIFACT_PATH}"
        )

        print("\n" + "=" * 70)
        print("ENTRENAMIENTO FINALIZADO CORRECTAMENTE")
        print("=" * 70)

        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-score: {f1:.4f}")

        print(
            f"Modelo local: {MODEL_FILE}"
        )

        print(
            f"MLflow Run ID: {run_id}"
        )

        print(
            f"Model URI para FastAPI: {model_uri}"
        )

        print(
            f"Model URI reportada por MLflow: "
            f"{model_info.model_uri}"
        )

        print("=" * 70)


if __name__ == "__main__":
    train_model()