.DEFAULT_GOAL := help

UV ?= uv
PYTHON ?= python
API_HOST ?= 127.0.0.1
API_PORT ?= 8000
MLFLOW_HOST ?= 127.0.0.1
MLFLOW_PORT ?= 5000
MLFLOW_BACKEND_STORE_URI ?= sqlite:///ml/mlflow.db

.PHONY: help install api mlflow-ui check

help:
	@echo Available targets:
	@echo   install    Sync project dependencies from uv.lock
	@echo   api        Start the house-price website and API
	@echo   mlflow-ui  Start the MLflow tracking UI
	@echo   check      Validate the lockfile and Python syntax

install:
	$(UV) sync --locked

api:
	$(UV) run --locked uvicorn Api.app:app --reload --host $(API_HOST) --port $(API_PORT)

mlflow-ui:
	$(UV) run --locked mlflow ui --backend-store-uri $(MLFLOW_BACKEND_STORE_URI) --host $(MLFLOW_HOST) --port $(MLFLOW_PORT)

check:
	$(UV) lock --check
	$(PYTHON) -m compileall -q Api