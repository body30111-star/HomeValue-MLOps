# House Price Prediction API

The API serves the registered `house_price_model` from MLflow and logs each
prediction as a run in the `House Price API Predictions` experiment. The model
expects the same ten features used by the training notebook.

## Run locally

From the repository root, install the project dependencies and start the API:

```powershell
make install
make api
```

The API defaults to `ml/mlflow.db`, the tracking database used by the training
notebook. To use another tracking server, set `MLFLOW_TRACKING_URI` before
starting the API. Set `MLFLOW_MODEL_NAME` to use a different registered model
name; the API loads its latest ready version.

Open `http://127.0.0.1:8000` for the English, dark-mode house-price form. The interactive
API documentation remains available at `http://127.0.0.1:8000/docs`, and
`GET /health` reports the loaded model and version.

## Make targets

Run `make` to list the available commands:

- `make install` syncs dependencies from `uv.lock`.
- `make api` starts the website and prediction API.
- `make mlflow-ui` starts MLflow at `http://127.0.0.1:5000`.
- `make check` checks the lockfile and Python syntax.

Override the default ports when needed, for example `make api API_PORT=8010`.

## Predict a house price

Send a `POST` request to `/predict` with the model's input features:

```json
{
  "bathrooms": 2.5,
  "sqft_living": 1800,
  "waterfront": 0,
  "view": 0,
  "grade": 7,
  "yr_built": 1990,
  "zipcode": 98103,
  "lat": 47.67,
  "long": -122.34,
  "sqft_living15": 1800
}
```

The response contains the predicted price in USD and the MLflow run ID. Each
successful request records its input features as run parameters and its
`predicted_price` as a metric in MLflow.

Start the MLflow UI from the repository root to inspect predictions:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///ml/mlflow.db --host 127.0.0.1 --port 5000
```

Then open `http://127.0.0.1:5000` and select the `House Price API Predictions`
experiment.

## Docker

The container loads the trained model from `models/best_model.pkl` and stores
prediction runs in the mounted `ml/mlflow.db`. Build from the repository root:

```powershell
docker build -t house-price-api -f docker/Dockerfile .
docker run --rm -p 8000:8000 --mount "type=bind,source=${PWD}\ml,target=/app/ml" house-price-api
```

Open `http://127.0.0.1:8000` for the website. Run `make mlflow-ui` in a second
terminal to inspect predictions logged by the container.