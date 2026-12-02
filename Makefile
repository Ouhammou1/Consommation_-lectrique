PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
MODE ?= quick

.PHONY: setup download preprocess analyze train evaluate pipeline pipeline-full backend frontend frontend-build notebook test clean-artifacts

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	cd frontend && npm install

download:
	$(PYTHON) scripts/download_dataset.py

preprocess:
	$(PYTHON) scripts/preprocess.py

analyze:
	$(PYTHON) scripts/analyze.py

train:
	$(PYTHON) scripts/train_models.py --mode $(MODE)

evaluate:
	$(PYTHON) scripts/evaluate_models.py

pipeline:
	$(PYTHON) scripts/run_pipeline.py --mode $(MODE)

pipeline-full:
	$(PYTHON) scripts/run_pipeline.py --mode full

backend:
	$(PYTHON) -m backend.app

frontend:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build

notebook:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/electricity_forecasting.ipynb

test:
	$(PYTHON) -m pytest -q tests
	cd frontend && npm run typecheck && npm test

clean-artifacts:
	rm -rf artifacts/models/* artifacts/metrics/* artifacts/forecasts/* artifacts/figures/* artifacts/analysis/*
