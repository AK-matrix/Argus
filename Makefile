# ARGUS developer entry points. All targets are POSIX-sh compatible and assume a
# Python environment with the dev extras installed (`pip install -e .[dev]`).

.DEFAULT_GOAL := help
PYTHON ?= python
ITCH_GLOB ?= data/itch/*.gz
MESSAGES ?= data/processed/AAPL_messages.csv

.PHONY: help
help: ## Show this help.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

.PHONY: install
install: ## Install the package with dev extras.
	$(PYTHON) -m pip install -e .[dev]

.PHONY: build-ext
build-ext: ## Compile the Cython LOB hot path in place (requires a C compiler).
	$(PYTHON) setup.py build_ext --inplace

.PHONY: parse-itch
parse-itch: ## Stream the ITCH file and write AAPL_messages.csv.
	$(PYTHON) -m argus.ingestion.itch_parser --input "$(ITCH_GLOB)" --output "$(MESSAGES)"

.PHONY: replay
replay: ## Replay AAPL_messages.csv through the LOB in INSTANT mode.
	$(PYTHON) -m argus.pipeline.runner --messages "$(MESSAGES)" --replay-speed INSTANT --no-io --no-infer

.PHONY: train
train: ## Train DeepLOB and export deeplob.onnx.
	$(PYTHON) -m argus.ml.training.train --messages "$(MESSAGES)"

.PHONY: proto
proto: ## Regenerate gRPC stubs from argus.proto.
	$(PYTHON) -m grpc_tools.protoc -I argus/api/grpc \
		--python_out=argus/api/grpc/generated \
		--grpc_python_out=argus/api/grpc/generated \
		argus/api/grpc/argus.proto

.PHONY: up
up: ## Start the full stack via Docker Compose.
	docker compose up -d --build

.PHONY: down
down: ## Stop the stack and remove volumes.
	docker compose down -v

.PHONY: test
test: ## Run the unit test suite.
	$(PYTHON) -m pytest tests/unit

.PHONY: test-all
test-all: ## Run unit + integration + benchmark suites.
	$(PYTHON) -m pytest tests

.PHONY: lint
lint: ## Run ruff and mypy --strict.
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy argus

.PHONY: format
format: ## Auto-fix lint issues.
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .
