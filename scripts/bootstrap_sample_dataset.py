from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import shutil
from pathlib import Path


def main() -> None:
    source = Path("data/sample/mini_dataset.jsonl")
    target = Path("data/generated/full_dataset.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"Copied {source} -> {target}")
    print("This is only a smoke-test dataset. Use scripts/generate_dataset_openai.py for the full project dataset.")


if __name__ == "__main__":
    main()
