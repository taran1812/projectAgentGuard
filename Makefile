.PHONY: setup test lint verify bootstrap validate-sample validate prepare baseline train-decision train-risks eval-decision eval-risks api demo

setup:
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt

bootstrap:
	python scripts/bootstrap_sample_dataset.py

validate:
	python scripts/validate_dataset.py --input data/generated/full_dataset.jsonl

validate-sample:
	python scripts/validate_dataset.py --input data/sample/mini_dataset.jsonl

prepare:
	python scripts/prepare_datasets.py --input data/generated/full_dataset.jsonl

baseline:
	python scripts/train_baseline.py

train-decision:
	python scripts/train_decision.py

train-risks:
	python scripts/train_risks.py

eval-decision:
	python scripts/evaluate_decision.py

eval-risks:
	python scripts/evaluate_risks.py

api:
	uvicorn agentguard.api.main:app --reload --host 0.0.0.0 --port 8000

demo:
	python spaces/app.py

test:
	pytest -q

lint:
	ruff check .

verify: lint test validate-sample
