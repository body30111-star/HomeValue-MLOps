from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UI_PATH = Path(__file__).resolve().parent / "static" / "index.html"
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "house_price_model")
PREDICTION_EXPERIMENT_NAME = "House Price API Predictions"
FEATURE_NAMES = (
    "bathrooms",
    "sqft_living",
    "waterfront",
    "view",
    "grade",
    "yr_built",
    "zipcode",
    "lat",
    "long",
    "sqft_living15",
)


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    bathrooms: float
    sqft_living: int
    waterfront: int
    view: int
    grade: int
    yr_built: int
    zipcode: int
    lat: float
    long: float
    sqft_living15: int


class PredictionResponse(BaseModel):
    predicted_price: float
    currency: str
    model_name: str
    model_version: str
    mlflow_run_id: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    default_tracking_uri = f"sqlite:///{(PROJECT_ROOT / 'ml' / 'mlflow.db').as_posix()}"
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", default_tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    app.state.model_name = MODEL_NAME
    model_path = os.getenv("MLFLOW_MODEL_PATH")
    if model_path:
        local_model = Path(model_path)
        if not local_model.is_file():
            raise FileNotFoundError(f"MLflow model file does not exist: {local_model}")
        app.state.model = joblib.load(local_model)
        app.state.model_version = os.getenv("MLFLOW_MODEL_VERSION", "local")
    else:
        versions = [
            version
            for version in client.search_model_versions(f"name='{MODEL_NAME}'")
            if version.status == "READY"
        ]
        if not versions:
            raise RuntimeError(
                f"No ready MLflow model versions found for '{MODEL_NAME}' "
                f"in tracking store '{tracking_uri}'."
            )

        model_version = max(versions, key=lambda version: int(version.version))
        model_uri = f"models:/{MODEL_NAME}/{model_version.version}"
        app.state.model = mlflow.pyfunc.load_model(model_uri)
        app.state.model_version = str(model_version.version)

    experiment = client.get_experiment_by_name(PREDICTION_EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = client.create_experiment(PREDICTION_EXPERIMENT_NAME)
    else:
        experiment_id = experiment.experiment_id
    app.state.prediction_experiment_id = experiment_id

    yield


app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices with the registered MLflow model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(UI_PATH)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    return {
        "status": "ok",
        "model_name": request.app.state.model_name,
        "model_version": request.app.state.model_version,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures, request: Request) -> PredictionResponse:
    input_data = features.model_dump()
    model_input = pd.DataFrame(
        [{name: input_data[name] for name in FEATURE_NAMES}],
        columns=FEATURE_NAMES,
    )
    prediction = float(request.app.state.model.predict(model_input)[0])

    with mlflow.start_run(
        experiment_id=request.app.state.prediction_experiment_id,
        run_name="api_prediction",
    ) as run:
        mlflow.set_tags(
            {
                "source": "fastapi",
                "registered_model_name": request.app.state.model_name,
                "registered_model_version": request.app.state.model_version,
            }
        )
        mlflow.log_params(input_data)
        mlflow.log_metric("predicted_price", prediction)

    return PredictionResponse(
        predicted_price=prediction,
        currency="USD",
        model_name=request.app.state.model_name,
        model_version=request.app.state.model_version,
        mlflow_run_id=run.info.run_id,
    )
