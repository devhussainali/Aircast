# AirCast task runner. Run `make help` to list targets.
.DEFAULT_GOAL := help
UV ?= uv
RUN := $(UV) run
# uv flags .venv "hidden" on macOS and Python 3.12 skips hidden .pth files, which breaks the
# editable install. Putting src/ on PYTHONPATH makes `import aircast` work regardless.
export PYTHONPATH := src

.PHONY: help setup lint format typecheck test test-all data validate preprocess train

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Create the virtualenv (Python 3.12) and install all dependencies
	$(UV) sync --all-extras
	$(RUN) pre-commit install

lint: ## Lint and check formatting (no changes)
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

format: ## Auto-fix lint issues and format code
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests

typecheck: ## Static type checking with mypy (strict)
	$(RUN) mypy

test: ## Fast tests (no full dataset needed)
	$(RUN) pytest -m "not slow" --cov=aircast --cov-report=term-missing

test-all: ## All tests, including ones that need the full dataset
	$(RUN) pytest --cov=aircast --cov-report=term-missing

data: ## Ingest raw data (download + checksum + extract)
	$(RUN) aircast ingest

validate: ## Validate raw data, write reports/validation/raw_validation.json
	$(RUN) aircast validate

preprocess: ## Clean data -> data/interim/clean.parquet
	$(RUN) aircast preprocess

train: ## Run experiments and save the selected model
	$(RUN) aircast train
