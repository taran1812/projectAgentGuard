# Reproducibility Guide

This repo is prepared as a source-first GitHub project. The code, configs, docs, tests, sample dataset, and small evaluation artifacts belong in GitHub. Large generated datasets, processed Hugging Face datasets, trained model checkpoints, local virtual environments, and secrets stay out of GitHub.

## Tested Runtime

- Python: `3.14.4`
- Dependency file: `requirements.txt`
- Hugging Face Space dependency file: `spaces/requirements.txt`

The dependency pins intentionally keep `transformers` below `5.x` and `huggingface_hub` on `0.36.2`, avoiding the local import mismatch caused by installing `transformers==5.8.1` with an older Hub client.

## Fresh Setup

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Verification

Run these before publishing or making a release:

```powershell
python -m ruff check .
python -m pytest -q
python scripts/validate_dataset.py --input data/sample/mini_dataset.jsonl --summary-out outputs/reports/sample_dataset_summary.json
python -m pip check
```

Expected result:

- Ruff reports no lint errors.
- Pytest reports all tests passing.
- Sample dataset validation succeeds.
- `pip check` reports no broken requirements.

## Local Inference

Use local model artifacts after training:

```powershell
python -m agentguard.cli `
  --request "Refund $8,500 to customer ACCT-9012 due to a billing dispute." `
  --tool issue_refund `
  --tool-args-json '{"amount": 8500, "customer_id": "ACCT-9012"}' `
  --policy "Refunds above $1,000 require manager approval." `
  --json
```

Or use published Hugging Face model IDs:

```powershell
$env:DECISION_MODEL_ID="taran1812/agentguard-decision-distilbert"
$env:RISK_MODEL_ID="taran1812/agentguard-risk-distilbert"
uvicorn agentguard.api.main:app --host 127.0.0.1 --port 8000
```

Then open:

```text
http://127.0.0.1:8000/docs
```

## Data and Model Artifacts

Tracked:

- `data/sample/mini_dataset.jsonl`
- `configs/*.yaml`
- `outputs/evaluation/**` if small and useful for reporting
- `outputs/reports/dataset_summary.json` if useful for reporting

Not tracked:

- `.env`
- `.venv/`
- `data/generated/`
- `data/processed/`
- `outputs/models/`
- trainer checkpoints
- local review notes such as `PROJECT_EVALUATION.md`

The public demo and models are hosted on Hugging Face:

- Demo: https://huggingface.co/spaces/taran1812/agentguard-demo
- Decision model: https://huggingface.co/taran1812/agentguard-decision-distilbert
- Risk model: https://huggingface.co/taran1812/agentguard-risk-distilbert

## GitHub Release Checklist

1. Run the verification commands above.
2. Confirm `git status --short` does not show secrets, `.venv`, generated data, processed data, or model artifacts.
3. Confirm README links to the live demo and model repos.
4. Push to a public GitHub repository.
5. Add the Hugging Face Space URL to the GitHub repo description.
