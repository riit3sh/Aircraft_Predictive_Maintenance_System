.PHONY: setup process train evaluate serve all clean

PYTHON = ../venv/bin/python
PIP = ../venv/bin/pip

setup:
	@echo "Installing dependencies..."
	$(PIP) install -r requirements.txt

process:
	@echo "Running Data Preprocessing..."
	$(PYTHON) src/features/build_features.py

train:
	@echo "Training Model..."
	$(PYTHON) src/training/train.py

evaluate:
	@echo "Evaluating Model..."
	$(PYTHON) src/evaluation/evaluate.py

serve:
	@echo "Starting API Server..."
	../venv/bin/uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

all: process train evaluate

clean:
	rm -rf data/processed/* models/* eval/*
