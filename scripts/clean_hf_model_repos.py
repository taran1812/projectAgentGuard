from __future__ import annotations

import os

from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
DECISION_REPO_ID = os.getenv("HF_DECISION_REPO_ID")
RISK_REPO_ID = os.getenv("HF_RISK_REPO_ID")

if not HF_TOKEN:
    raise RuntimeError("Missing HF_TOKEN in .env")

if not DECISION_REPO_ID or not RISK_REPO_ID:
    raise RuntimeError("Missing HF_DECISION_REPO_ID or HF_RISK_REPO_ID in .env")

api = HfApi(token=HF_TOKEN)

DELETE_PATTERNS = [
    "checkpoint-*",
    "checkpoint-*/**",
]


def clean_repo(repo_id: str) -> None:
    print(f"Cleaning checkpoint folders from {repo_id}...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=".",
        path_in_repo=".",
        allow_patterns=[],
        delete_patterns=DELETE_PATTERNS,
        commit_message="Remove training checkpoints and optimizer states",
    )
    print(f"Finished cleaning {repo_id}")


def main() -> None:
    clean_repo(DECISION_REPO_ID)
    clean_repo(RISK_REPO_ID)


if __name__ == "__main__":
    main()