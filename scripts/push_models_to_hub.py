from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()


def upload_folder(api: HfApi, folder_path: str, repo_id: str, repo_type: str = "model") -> None:
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type=repo_type)
    print(f"Uploaded {folder} -> {repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push AgentGuard models to the Hugging Face Hub.")
    parser.add_argument("--decision-dir", default="outputs/models/decision_model")
    parser.add_argument("--risk-dir", default="outputs/models/risk_model")
    parser.add_argument("--decision-repo-id", default=os.getenv("HF_DECISION_REPO_ID"))
    parser.add_argument("--risk-repo-id", default=os.getenv("HF_RISK_REPO_ID"))
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Missing HF_TOKEN. Add it to .env or login with the hf CLI.")
    if not args.decision_repo_id or not args.risk_repo_id:
        raise RuntimeError("Missing decision or risk repo id. Set env vars or pass CLI options.")

    api = HfApi(token=token)
    upload_folder(api, args.decision_dir, args.decision_repo_id)
    upload_folder(api, args.risk_dir, args.risk_repo_id)


if __name__ == "__main__":
    main()
