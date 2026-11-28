FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /uvx /bin/

WORKDIR /app

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_TRACKING_URI=sqlite:////app/ml/mlflow.db \
    MLFLOW_MODEL_PATH=/app/models/best_model.pkl \
    MLFLOW_MODEL_VERSION=1

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev

RUN mkdir -p /app/ml

COPY Api ./Api
COPY models/best_model.pkl ./models/best_model.pkl

EXPOSE 8000

CMD ["uvicorn", "Api.app:app", "--host", "0.0.0.0", "--port", "8000"]