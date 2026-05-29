from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
from pathlib import Path

from agentguard.dataset_utils import label_distribution, load_validated_examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate AgentGuard JSONL dataset.")
    parser.add_argument("--input", default="data/sample/mini_dataset.jsonl")
    parser.add_argument("--summary-out", default="outputs/reports/dataset_summary.json")
    args = parser.parse_args()

    examples = load_validated_examples(args.input)
    summary = label_distribution(examples)
    out = Path(args.summary_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Validated {len(examples)} examples from {args.input}")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary to {out}")


if __name__ == "__main__":
    main()
