import os
import time
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field


BASE_DIR = Path(__file__).resolve().parent

# Base de datos local donde están registrados los experimentos.
DEFAULT_TRACKING_URI = (
    f"sqlite:///{(BASE_DIR / 'mlflow.db').resolve().as_posix()}"
)

# La configuración puede recibirse desde variables de entorno.
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    DEFAULT_TRACKING_URI,
)

RUN_ID = os.getenv(
    "MLFLOW_RUN_ID",
    "",
)

MODEL_ARTIFACT_PATH = os.getenv(
    "MLFLOW_MODEL_ARTIFACT",
    "iris_model",
)

SPECIES_NAMES = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}

FEATURE_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

# El modelo se cargará una sola vez al iniciar la API.
model: Any = None

# =========================================================
# LOGS ESTRUCTURADOS
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)

logger = logging.getLogger("iris_api")


class IrisInput(BaseModel):
    """
    Contrato estricto de entrada para la inferencia.

    Las peticiones deben incluir exactamente los cuatro campos
    definidos, con valores numéricos y dentro de los rangos
    permitidos.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    sepal_length: float = Field(
        ge=4.0,
        le=8.0,
        description="Longitud del sépalo en centímetros.",
        examples=[5.1],
    )

    sepal_width: float = Field(
        ge=2.0,
        le=4.5,
        description="Ancho del sépalo en centímetros.",
        examples=[3.5],
    )

    petal_length: float = Field(
        ge=1.0,
        le=7.0,
        description="Longitud del pétalo en centímetros.",
        examples=[1.4],
    )

    petal_width: float = Field(
        ge=0.1,
        le=2.5,
        description="Ancho del pétalo en centímetros.",
        examples=[0.2],
    )


class HealthResponse(BaseModel):
    status: str
    model_status: str
    model_name: str
    run_id: str
    tracking_uri: str


class PredictionResponse(BaseModel):
    prediction: str
    class_id: int
    confidence: float | None
    model_run_id: str
    process_time_ms: float


class ModelInfoResponse(BaseModel):
    model_name: str
    algorithm: str
    accuracy: float
    training_date: str
    run_id: str


def load_mlflow_model() -> Any:
    """Carga desde MLflow el modelo asociado al RUN_ID."""

    if not RUN_ID:
        raise RuntimeError(
            "No se definió la variable MLFLOW_RUN_ID. "
            "Configure el RUN_ID antes de iniciar la API."
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model_uri = (
        f"runs:/{RUN_ID}/{MODEL_ARTIFACT_PATH}"
    )

    print("=" * 60)
    print("Cargando modelo desde MLflow")
    print(f"Tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"Run ID: {RUN_ID}")
    print(f"Model URI: {model_uri}")
    print("=" * 60)

    try:
        loaded_model = mlflow.sklearn.load_model(
            model_uri
        )

        print("Modelo cargado correctamente.")

        return loaded_model

    except Exception as error:
        raise RuntimeError(
            "No fue posible cargar el modelo desde MLflow. "
            "Verifique el RUN_ID, el tracking URI y el nombre "
            f"del artefacto '{MODEL_ARTIFACT_PATH}'."
        ) from error


def get_run_information():
    """
    Consulta en MLflow la información del Run utilizado por la API.
    """

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = mlflow.tracking.MlflowClient()

    run = client.get_run(RUN_ID)

    return run


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Ejecuta acciones durante el inicio y cierre de la API.

    El modelo se carga una sola vez al iniciar la aplicación,
    no en cada petición.
    """

    global model

    model = load_mlflow_model()

    yield

    model = None


app = FastAPI(
    title="API de Clasificación de Flores Iris",
    description=(
        "Servicio de inferencia que carga un modelo "
        "Random Forest registrado en MLflow."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_process_time(
    request: Request,
    call_next,
) -> Response:
    """
    Calcula el tiempo total de procesamiento de cada petición.
    """

    start_time = time.perf_counter()

    response = await call_next(request)

    process_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    response.headers["X-Process-Time-Ms"] = (
        f"{process_time_ms:.3f}"
    )

    return response


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "API de clasificación Iris",
        "documentation": "/docs",
        "health": "/health",
        "prediction": "/predict",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health() -> HealthResponse:
    """
    Informa si la aplicación y el modelo están disponibles.
    """

    model_is_loaded = model is not None

    return HealthResponse(
        status="online",
        model_status=(
            "loaded"
            if model_is_loaded
            else "not_loaded"
        ),
        model_name="RandomForestClassifier",
        run_id=RUN_ID,
        tracking_uri=MLFLOW_TRACKING_URI,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
)
def model_info() -> ModelInfoResponse:
    """
    Retorna metadatos del modelo utilizado por la API.
    """

    try:
        run = get_run_information()

        accuracy = run.data.metrics.get(
            "accuracy",
            0.0,
        )

        algorithm = run.data.params.get(
            "algorithm",
            "Unknown",
        )

        training_date = datetime.fromtimestamp(
            run.info.start_time / 1000,
            tz=timezone.utc,
        ).isoformat()

        return ModelInfoResponse(
            model_name="iris_model",
            algorithm=algorithm,
            accuracy=accuracy,
            training_date=training_date,
            run_id=RUN_ID,
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "No fue posible consultar "
                "los metadatos del modelo."
            ),
        ) from error


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    data: IrisInput,
) -> PredictionResponse:
    """
    Valida la entrada y ejecuta la inferencia.
    """

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo no está disponible.",
        )

    prediction_start = time.perf_counter()

    try:
        input_data = pd.DataFrame(
            [
                {
                    "sepal_length": data.sepal_length,
                    "sepal_width": data.sepal_width,
                    "petal_length": data.petal_length,
                    "petal_width": data.petal_width,
                }
            ],
            columns=FEATURE_NAMES,
        )

        predicted_class = int(
            model.predict(input_data)[0]
        )

        confidence: float | None = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(
                input_data
            )[0]

            confidence = round(
                float(max(probabilities)),
                4,
            )

        process_time_ms = (
            time.perf_counter() - prediction_start
        ) * 1000

        log_data = {
            "event": "prediction",
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "prediction": SPECIES_NAMES[
                predicted_class
            ],
            "class_id": predicted_class,
            "confidence": confidence,
            "model_run_id": RUN_ID,
            "process_time_ms": round(
                process_time_ms,
                3,
            ),
        }

        logger.info(
            json.dumps(
                log_data,
                ensure_ascii=False,
            )
        )

        return PredictionResponse(
            prediction=SPECIES_NAMES[
                predicted_class
            ],
            class_id=predicted_class,
            confidence=confidence,
            model_run_id=RUN_ID,
            process_time_ms=round(
                process_time_ms,
                3,
            ),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "No fue posible realizar "
                "la predicción."
            ),
        ) from error