from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
HF_SPACE_REPO_ID = os.getenv("HF_SPACE_REPO_ID")

if not HF_TOKEN:
    raise RuntimeError("Missing HF_TOKEN in .env")

if not HF_SPACE_REPO_ID:
    raise RuntimeError("Missing HF_SPACE_REPO_ID in .env")

api = HfApi(token=HF_TOKEN)

ROOT = Path(__file__).resolve().parents[1]

FILES_TO_UPLOAD = [
    # Space entrypoint
    (ROOT / "spaces" / "app.py", "app.py"),
    (ROOT / "spaces" / "requirements.txt", "requirements.txt"),
    (ROOT / "spaces" / "README.md", "README.md"),

    # AgentGuard package
    (ROOT / "agentguard" / "__init__.py", "agentguard/__init__.py"),
    (ROOT / "agentguard" / "constants.py", "agentguard/constants.py"),
    (ROOT / "agentguard" / "schemas.py", "agentguard/schemas.py"),
    (ROOT / "agentguard" / "formatting.py", "agentguard/formatting.py"),
    (ROOT / "agentguard" / "explain.py", "agentguard/explain.py"),
    (ROOT / "agentguard" / "io_utils.py", "agentguard/io_utils.py"),
    (ROOT / "agentguard" / "dataset_utils.py", "agentguard/dataset_utils.py"),
    (ROOT / "agentguard" / "training_utils.py", "agentguard/training_utils.py"),
    (ROOT / "agentguard" / "predictors.py", "agentguard/predictors.py"),
    (ROOT / "agentguard" / "decision_engine.py", "agentguard/decision_engine.py"),

    # Runtime configuration
    (ROOT / "configs" / "decision_thresholds.yaml", "configs/decision_thresholds.yaml"),
]


def upload_file(local_path: Path, repo_path: str) -> None:
    if not local_path.exists():
        raise FileNotFoundError(f"Missing required file: {local_path}")

    print(f"Uploading {local_path} -> {repo_path}")

    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=repo_path,
        repo_id=HF_SPACE_REPO_ID,
        repo_type="space",
        commit_message=f"Upload {repo_path}",
    )


def main() -> None:
    print(f"Uploading AgentGuard Space files to {HF_SPACE_REPO_ID}")
    print("-" * 72)

    for local_path, repo_path in FILES_TO_UPLOAD:
        upload_file(local_path, repo_path)

    print("-" * 72)
    print("Space upload complete.")
    print(f"Check the Space repo: {HF_SPACE_REPO_ID}")


if __name__ == "__main__":
    main()