from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

from agentguard.dataset_utils import (
    examples_to_decision_rows,
    examples_to_risk_rows,
    load_validated_examples,
    split_rows,
    to_dataset_dict,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/validation/test datasets.")
    parser.add_argument("--input", default="data/generated/full_dataset.jsonl")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    examples = load_validated_examples(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    decision_rows = examples_to_decision_rows(examples)
    decision_splits = split_rows(decision_rows, stratify_key="label", seed=args.seed)
    decision_ds = to_dataset_dict(decision_splits)
    decision_path = output_dir / "decision_dataset"
    decision_ds.save_to_disk(str(decision_path))

    risk_rows = examples_to_risk_rows(examples)
    # Multi-label stratification is complex; use deterministic randomized split.
    risk_splits = split_rows(risk_rows, stratify_key=None, seed=args.seed)
    risk_ds = to_dataset_dict(risk_splits)
    risk_path = output_dir / "risk_dataset"
    risk_ds.save_to_disk(str(risk_path))

    print(f"Saved decision dataset to {decision_path}")
    print(f"Saved risk dataset to {risk_path}")
    print({split: len(decision_ds[split]) for split in decision_ds.keys()})


if __name__ == "__main__":
    main()
