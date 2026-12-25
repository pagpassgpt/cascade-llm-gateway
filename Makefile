.PHONY: install dev test lint typecheck coverage bench eval run compose-up compose-down

install:
	python3 -m pip install -e ".[dev]"

dev: install

test:
	PYTHONPATH=src python3 -m pytest -o addopts= --tb=short

coverage:
	PYTHONPATH=src python3 -m pytest -o addopts= --cov=cascade --cov-report=term-missing --cov-fail-under=90

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

typecheck:
	mypy src/cascade

bench:
	PYTHONPATH=src python3 scripts/benchmark.py --requests 400 --concurrency 20

eval:
	PYTHONPATH=src python3 scripts/evaluate_routing.py --prompts 1000 --seed 42

run:
	PYTHONPATH=src CASCADE_STORE=memory python3 -m cascade

compose-up:
	docker compose up --build -d

compose-down:
	docker compose down
