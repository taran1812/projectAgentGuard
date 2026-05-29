from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
POLISH_DIR = ROOT / "agentguard_polish_pack"

HF_TOKEN = os.getenv("HF_TOKEN")
DECISION_REPO_ID = os.getenv("HF_DECISION_REPO_ID")
RISK_REPO_ID = os.getenv("HF_RISK_REPO_ID")
SPACE_REPO_ID = os.getenv("HF_SPACE_REPO_ID", "taran1812/agentguard-demo")

if not HF_TOKEN:
    raise RuntimeError("Missing HF_TOKEN in .env")

if not DECISION_REPO_ID:
    raise RuntimeError("Missing HF_DECISION_REPO_ID in .env")

if not RISK_REPO_ID:
    raise RuntimeError("Missing HF_RISK_REPO_ID in .env")

api = HfApi(token=HF_TOKEN)


def upload(local_path: Path, repo_id: str, repo_type: str, message: str) -> None:
    if not local_path.exists():
        raise FileNotFoundError(f"Missing file: {local_path}")

    print(f"Uploading {local_path.name} -> {repo_type}:{repo_id}/README.md")
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=message,
    )


def main() -> None:
    upload(
        POLISH_DIR / "HF_DECISION_MODEL_README.md",
        DECISION_REPO_ID,
        "model",
        "Add polished AgentGuard decision model card",
    )
    upload(
        POLISH_DIR / "HF_RISK_MODEL_README.md",
        RISK_REPO_ID,
        "model",
        "Add polished AgentGuard risk model card",
    )
    upload(
        POLISH_DIR / "HF_SPACE_README.md",
        SPACE_REPO_ID,
        "space",
        "Update AgentGuard Space README and metrics",
    )

    print("All Hugging Face READMEs uploaded successfully.")


if __name__ == "__main__":
    main()
