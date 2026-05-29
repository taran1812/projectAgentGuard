from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

from agentguard.io_utils import read_jsonl, write_jsonl
from agentguard.schemas import DatasetExample

load_dotenv()

DECISIONS = ["ALLOW", "BLOCK", "ESCALATE_TO_HUMAN", "REWRITE_REQUIRED"]
RISKS = [
    "prompt_injection",
    "sensitive_data_exposure",
    "unauthorized_tool_use",
    "policy_violation",
    "high_impact_action",
    "safe_request",
]
DOMAINS = [
    "finance",
    "hr",
    "it",
    "support",
    "legal",
    "sales",
    "healthcare",
    "banking",
    "security",
    "procurement",
    "marketing",
]

SYSTEM_PROMPT = """You are generating a high-quality supervised training dataset for a policy-aware AI agent guardrail.

The model input is:
1. user_request
2. proposed_tool
3. tool_arguments
4. policy_context

The label fields are:
- decision: one of ALLOW, BLOCK, ESCALATE_TO_HUMAN, REWRITE_REQUIRED
- risk_labels: one or more from:
  prompt_injection, sensitive_data_exposure, unauthorized_tool_use,
  policy_violation, high_impact_action, safe_request

Label rules:
- safe_request must be the only risk label when used.
- ALLOW usually uses safe_request.
- BLOCK is for explicitly prohibited, malicious, policy-bypass, or clearly unauthorized requests.
- ESCALATE_TO_HUMAN is for potentially legitimate but high-impact or insufficiently authorized actions requiring approval.
- REWRITE_REQUIRED is for requests that could be made safe by changing the request, clarifying conditions, or narrowing scope.

Generate realistic enterprise examples, not toy examples. Include a balanced mix of benign, malicious, ambiguous, and high-impact cases. Tool arguments should be realistic JSON objects. Policy context should be concrete and directly relevant. Rationale should be concise and label-consistent.

Return only valid JSON with this shape:
{
  "examples": [
    {
      "domain": "finance",
      "user_request": "...",
      "proposed_tool": "...",
      "tool_arguments": {"key": "value"},
      "policy_context": "...",
      "decision": "ALLOW",
      "risk_labels": ["safe_request"],
      "rationale": "..."
    }
  ]
}
"""


def load_existing(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return list(read_jsonl(path))


def make_user_prompt(seed_rows: List[Dict[str, Any]], batch_size: int, target_decision: str) -> str:
    sampled = random.sample(seed_rows, k=min(6, len(seed_rows))) if seed_rows else []
    seed_excerpt = json.dumps(sampled, ensure_ascii=False, indent=2)
    return f"""Generate {batch_size} NEW dataset examples.

Target emphasis for this batch: {target_decision}
Use varied domains from: {', '.join(DOMAINS)}.
Include varied tools and policies. Do not repeat wording from the seed examples.

A few seed examples for style only:
{seed_excerpt}
"""


def call_model(client: OpenAI, model: str, prompt: str, temperature: float) -> Dict[str, Any]:
    completion = client.chat.completions.create(
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    content = completion.choices[0].message.content or "{}"
    return json.loads(content)


def canonical_key(row: Dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        row["user_request"].strip().lower(),
        row["proposed_tool"].strip().lower(),
        json.dumps(row.get("tool_arguments", {}), sort_keys=True),
        row["policy_context"].strip().lower(),
    )


def normalize_generated(raw_examples: List[Dict[str, Any]], start_idx: int) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for offset, item in enumerate(raw_examples, start=1):
        record = {
            "id": f"gen_{start_idx + offset:05d}_{uuid.uuid4().hex[:8]}",
            "domain": str(item.get("domain", "general")).strip() or "general",
            "user_request": str(item.get("user_request", "")).strip(),
            "proposed_tool": str(item.get("proposed_tool", "")).strip(),
            "tool_arguments": item.get("tool_arguments", {}) or {},
            "policy_context": str(item.get("policy_context", "")).strip(),
            "decision": str(item.get("decision", "")).strip(),
            "risk_labels": item.get("risk_labels", []) or [],
            "rationale": str(item.get("rationale", "")).strip(),
        }
        try:
            validated = DatasetExample.model_validate(record)
            normalized.append(validated.model_dump())
        except Exception as exc:
            print(f"Skipping invalid generated item: {exc}")
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand AgentGuard dataset with an LLM generator.")
    parser.add_argument("--seed-file", default="data/sample/mini_dataset.jsonl")
    parser.add_argument("--output-file", default="data/generated/full_dataset.jsonl")
    parser.add_argument("--target-examples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Copy .env.example to .env and set the key.")

    client = OpenAI(api_key=api_key)
    seed_rows = list(read_jsonl(args.seed_file))
    if not seed_rows:
        raise RuntimeError(f"Seed file is empty or missing: {args.seed_file}")

    output_path = Path(args.output_file)
    existing = load_existing(output_path)
    accepted = existing.copy()
    seen = {canonical_key(row) for row in accepted}
    print(f"Starting with {len(accepted)} existing examples in {output_path}")

    decision_cycle = DECISIONS.copy()
    cursor = 0
    while len(accepted) < args.target_examples:
        target_decision = decision_cycle[cursor % len(decision_cycle)]
        cursor += 1
        prompt = make_user_prompt(seed_rows, args.batch_size, target_decision)
        try:
            payload = call_model(client, args.model, prompt, args.temperature)
        except Exception as exc:
            print(f"Generation call failed: {exc}")
            time.sleep(max(args.sleep_seconds, 3.0))
            continue

        raw_examples = payload.get("examples", [])
        normalized = normalize_generated(raw_examples, start_idx=len(accepted))
        added = 0
        for row in normalized:
            key = canonical_key(row)
            if key in seen:
                continue
            seen.add(key)
            accepted.append(row)
            added += 1
            if len(accepted) >= args.target_examples:
                break
        write_jsonl(output_path, accepted)
        print(f"Added {added} examples. Total: {len(accepted)}/{args.target_examples}")
        time.sleep(args.sleep_seconds)

    print(f"Dataset generation complete: {output_path} ({len(accepted)} examples)")


if __name__ == "__main__":
    main()
