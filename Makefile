PY ?= python

.PHONY: install tables figures lint format test all

install:  ## Install dev dependencies and the local package
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e .

tables:  ## Rebuild reports/tables/ (Part I needs the Kaggle data in data/raw/)
	$(PY) scripts/extract_report_tables.py
	$(PY) scripts/part1_summary.py

figures:  ## Rebuild reports/figures/ from reports/tables/ (no raw data needed)
	$(PY) scripts/make_figures.py

lint:
	ruff check src scripts tests
	ruff format --check src scripts tests

format:
	ruff check --fix src scripts tests
	ruff format src scripts tests

test:
	$(PY) -m pytest -q

all: lint test figures
