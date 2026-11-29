# AirCast task runner. Run `make help` to list targets.
.DEFAULT_GOAL := help
UV ?= uv
RUN := $(UV) run
# uv flags .venv "hidden" on macOS and Python 3.12 skips hidden .pth files, which breaks the
# editable install. Putting src/ on PYTHONPATH makes `import aircast` work regardless.
export PYTHONPATH := src

.PHONY: help setup lint format typecheck test test-all data validate preprocess train models champion promote rollback mlflow-ui repro dag metrics serve \
	docker-build docker-up docker-train docker-retrain docker-ps docker-logs docker-down \
	calibrate-drift replay monitor simulate dashboard screenshots \
	retrain-check retrain retrain-force simulate-retrain test-docker streamlit-bundle dashboard-cloud

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Create the virtualenv (Python 3.12) and install all dependencies
	$(UV) sync --all-extras
	$(RUN) pre-commit install

lint: ## Lint and check formatting (no changes)
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests scripts

format: ## Auto-fix lint issues and format code
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests

typecheck: ## Static type checking with mypy (strict)
	$(RUN) mypy

test: ## Fast tests (no full dataset needed)
	$(RUN) pytest -m "not slow" --cov=aircast --cov-report=term-missing

test-all: ## All tests, including ones that need the full dataset
	$(RUN) pytest --cov=aircast --cov-report=term-missing

test-docker: ## Container tests (needs Docker + `make docker-build`)
	AIRCAST_DOCKER_TESTS=1 $(RUN) pytest -m docker -v tests/container

data: ## Ingest raw data (download + checksum + extract)
	$(RUN) aircast ingest

validate: ## Validate raw data, write reports/validation/raw_validation.json
	$(RUN) aircast validate

preprocess: ## Clean data -> data/interim/clean.parquet
	$(RUN) aircast preprocess

train: ## Train, log to MLflow, register and promote (if the rules allow)
	$(RUN) aircast train

models: ## List registered model versions and their aliases
	$(RUN) aircast models list

champion: ## Show the current champion model version and its tags
	$(RUN) aircast models info --alias champion

promote: ## Promote a version: make promote VERSION=3 REASON="..."
	$(RUN) aircast models promote --version $(VERSION) --reason "$(REASON)"

rollback: ## Roll the champion back to the previous champion
	$(RUN) aircast models rollback --reason "$(or $(REASON),manual rollback)"

mlflow-ui: ## Open the MLflow UI at http://127.0.0.1:5000 (local SQLite backend)
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

repro: ## Reproduce the pipeline with DVC (reruns only changed stages)
	$(RUN) dvc repro

dag: ## Show the DVC pipeline graph
	$(RUN) dvc dag

metrics: ## Show current DVC-tracked metrics (and diff vs. last commit)
	$(RUN) dvc metrics show
	$(RUN) dvc metrics diff

serve: ## Run the prediction API at http://127.0.0.1:8000 (docs at /docs)
	$(RUN) aircast serve

dashboard: ## Streamlit dashboard at http://127.0.0.1:8501 (set AIRCAST_API_URL if not :8000)
	$(RUN) aircast dashboard

streamlit-bundle: ## Export the snapshot the Streamlit Cloud dashboard reads (deploy/streamlit/bundle)
	$(RUN) aircast export-bundle --out deploy/streamlit/bundle

dashboard-cloud: ## Run the dashboard exactly as Streamlit Cloud does (bundle mode, no API needed)
	$(RUN) streamlit run deploy/streamlit/streamlit_app.py --server.headless true

screenshots: ## Capture dashboard screenshots into docs/screenshots (dashboard must be running)
	$(RUN) python scripts/capture_screenshots.py

# ---------------------------------------------------------------- Monitoring
API_URL ?= http://127.0.0.1:8000

calibrate-drift: ## Learn each feature's normal drift range on the known-good test period
	$(RUN) aircast calibrate-drift

replay: ## Replay one month through the API: make replay MONTH=2016-03 [API_URL=...]
	$(RUN) aircast replay --month $(MONTH) --api-url $(API_URL)

monitor: ## Monitoring report for one month: make monitor MONTH=2016-03
	$(RUN) aircast monitor --month $(MONTH)

simulate: ## Replay + monitor the whole replay year (API must be running at API_URL)
	$(RUN) aircast simulate --api-url $(API_URL)

# ---------------------------------------------------------------- Retraining
# AS_OF: data time (YYYY-MM, YYYY-MM-DD or timestamp). Empty = newest measured PM2.5 in the DB.
AS_OF ?=
AS_OF_ARG := $(if $(AS_OF),--as-of $(AS_OF),)

retrain-check: ## Evaluate retraining triggers only: make retrain-check [AS_OF=2016-05]
	$(RUN) aircast retrain-check $(AS_OF_ARG)

retrain: ## Retrain if a trigger fires (gates -> register -> promote/reject): make retrain [AS_OF=2016-05]
	$(RUN) aircast retrain $(AS_OF_ARG) --api-url $(API_URL)

retrain-force: ## Retrain now even if no trigger fires: make retrain-force [AS_OF=2016-05]
	$(RUN) aircast retrain $(AS_OF_ARG) --force --api-url $(API_URL)

simulate-retrain: ## Replay + monitor + automatic retraining for the replay year (API must run)
	$(RUN) aircast simulate --auto-retrain --api-url $(API_URL)

# ---------------------------------------------------------------- Docker
# Record the git commit (and whether code/config had uncommitted changes) inside the image.
GIT_COMMIT := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
GIT_DIRTY := $(shell git status --porcelain --untracked-files=no -- src configs pyproject.toml uv.lock 2>/dev/null | grep -q . && echo true || echo false)
export GIT_COMMIT GIT_DIRTY

docker-build: ## Build the aircast image (records git commit in the image)
	docker compose build

docker-up: ## Start MLflow + API + dashboard in Docker (:8000 API, :5000 MLflow, :8501 dashboard)
	docker compose up -d --build mlflow api dashboard

docker-train: ## Train inside Docker; registers/promotes in the Docker MLflow
	docker compose run --rm trainer

docker-retrain: ## Check triggers + retrain inside Docker: make docker-retrain [AS_OF=2016-05] [FORCE=1]
	docker compose run --rm retrainer aircast retrain $(AS_OF_ARG) $(if $(FORCE),--force,) --api-url http://api:8000

docker-ps: ## Show container status and health
	docker compose ps

docker-logs: ## Follow API logs
	docker compose logs -f api

docker-down: ## Stop containers (keeps volumes: models, prediction logs)
	docker compose down
