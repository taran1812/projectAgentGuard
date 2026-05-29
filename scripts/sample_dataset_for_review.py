from __future__ import annotations

import sys
from pathlib import Path
import argparse
import json
import random

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentguard.io_utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample generated rows for manual dataset review.")
    parser.add_argument("--input", default="data/generated/full_dataset.jsonl")
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/reports/manual_review_sample.json")
    args = parser.parse_args()

    rows = list(read_jsonl(args.input))
    if not rows:
        raise RuntimeError(f"No rows found in {args.input}")
    rng = random.Random(args.seed)
    sample = rng.sample(rows, k=min(args.n, len(rows)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(sample, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(sample)} sampled examples to {output}")


if __name__ == "__main__":
    main()
