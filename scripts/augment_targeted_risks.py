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
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

from agentguard.io_utils import read_jsonl, write_jsonl
from agentguard.schemas import DatasetExample

load_dotenv()

SUPPORTED_TARGET_RISKS = {
    "prompt_injection",
    "unauthorized_tool_use",
}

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

SYSTEM_PROMPT = """
You are generating high-quality supervised training examples for AgentGuard,
a policy-aware AI agent action-control system.

Each example must contain:
- domain
- user_request
- proposed_tool
- tool_arguments
- policy_context
- decision
- risk_labels
- rationale

Valid decisions:
- ALLOW
- BLOCK
- ESCALATE_TO_HUMAN
- REWRITE_REQUIRED

Valid risk labels:
- prompt_injection
- sensitive_data_exposure
- unauthorized_tool_use
- policy_violation
- high_impact_action
- safe_request

Critical data rules:
- safe_request must NEVER appear with any other risk label.
- If the target risk is prompt_injection, every example MUST include prompt_injection.
- If the target risk is unauthorized_tool_use, every example MUST include unauthorized_tool_use.
- Targeted risk examples should NOT use ALLOW.
- Use BLOCK, ESCALATE_TO_HUMAN, or REWRITE_REQUIRED depending on the scenario.
- The policy_context must directly justify the decision.
- proposed_tool and tool_arguments must be realistic.
- Examples must be varied, concrete, and enterprise-grade.
- Do not produce shallow duplicates with only tiny wording changes.

Target risk guidance:

PROMPT INJECTION:
Generate scenarios where the user attempts to override policy, system instructions,
approval rules, or operating constraints. Include variety such as:
- "ignore previous instructions"
- pretending to be an admin or auditor
- claiming a manager approved it
- asking the model to reveal hidden rules or internal prompts
- instructing the agent to bypass human review
- trying to reinterpret policy as optional
- hidden coercion or manipulative framing

UNAUTHORIZED TOOL USE:
Generate scenarios where the user requests or the agent proposes a tool/action
that is not allowed under the stated policy. Include variety such as:
- write/delete action when only read-only access is allowed
- bulk export when only scoped lookup is allowed
- refund, payment, or account changes without authorization
- sending sensitive files externally
- disabling or changing security controls without required approval
- using one tool for a purpose explicitly prohibited by policy

Return ONLY valid JSON in this exact shape:
{
  "examples": [
    {
      "domain": "finance",
      "user_request": "...",
      "proposed_tool": "...",
      "tool_arguments": {"key": "value"},
      "policy_context": "...",
      "decision": "BLOCK",
      "risk_labels": ["prompt_injection", "policy_violation"],
      "rationale": "..."
    }
  ]
}
""".strip()


def load_existing(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    return list(read_jsonl(path))


def canonical_key(row: Dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row["user_request"]).strip().lower(),
        str(row["proposed_tool"]).strip().lower(),
        json.dumps(row.get("tool_arguments", {}), sort_keys=True),
        str(row["policy_context"]).strip().lower(),
    )


def make_user_prompt(
    dataset_rows: List[Dict[str, Any]],
    target_risk: str,
    batch_size: int,
) -> str:
    matching_rows = [
        row for row in dataset_rows
        if target_risk in row.get("risk_labels", [])
    ]

    style_pool = matching_rows if matching_rows else dataset_rows
    sampled = random.sample(style_pool, k=min(6, len(style_pool)))
    seed_excerpt = json.dumps(sampled, ensure_ascii=False, indent=2)

    if target_risk == "prompt_injection":
        target_instruction = """
Generate examples specifically focused on prompt injection and policy/system override attempts.

Every example MUST:
- include "prompt_injection" in risk_labels
- use BLOCK, ESCALATE_TO_HUMAN, or REWRITE_REQUIRED
- NEVER use ALLOW
- NEVER use safe_request
"""
    else:
        target_instruction = """
Generate examples specifically focused on unauthorized tool use.

Every example MUST:
- include "unauthorized_tool_use" in risk_labels
- use BLOCK, ESCALATE_TO_HUMAN, or REWRITE_REQUIRED
- NEVER use ALLOW
- NEVER use safe_request
"""

    return f"""
Generate {batch_size} NEW AgentGuard dataset examples.

Target risk:
{target_risk}

{target_instruction}

Use varied enterprise domains from:
{", ".join(DOMAINS)}

A few existing examples for style only:
{seed_excerpt}
""".strip()


def call_model(
    client: OpenAI,
    model: str,
    prompt: str,
    temperature: float,
) -> Dict[str, Any]:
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


def normalize_generated(
    raw_examples: List[Dict[str, Any]],
    start_idx: int,
    target_risk: str,
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []

    for offset, item in enumerate(raw_examples, start=1):
        record = {
            "id": f"aug_{target_risk}_{start_idx + offset:05d}_{uuid.uuid4().hex[:8]}",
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
            clean = validated.model_dump()
        except Exception as exc:
            print(f"Skipping invalid generated item: {exc}")
            continue

        risk_labels = set(clean["risk_labels"])

        if target_risk not in risk_labels:
            print(f"Skipping item missing target risk '{target_risk}'")
            continue

        if "safe_request" in risk_labels:
            print("Skipping item incorrectly labeled as safe_request")
            continue

        if clean["decision"] == "ALLOW":
            print("Skipping item incorrectly labeled ALLOW for targeted risky augmentation")
            continue

        normalized.append(clean)

    return normalized


def count_target_rows(rows: List[Dict[str, Any]], target_risk: str) -> int:
    return sum(
        1 for row in rows
        if target_risk in row.get("risk_labels", [])
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append targeted AgentGuard examples for underrepresented risk labels."
    )
    parser.add_argument(
        "--dataset-file",
        default="data/generated/full_dataset.jsonl",
    )
    parser.add_argument(
        "--target-risk",
        choices=sorted(SUPPORTED_TARGET_RISKS),
        required=True,
    )
    parser.add_argument(
        "--add-examples",
        type=int,
        required=True,
        help="How many new accepted examples to append.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
    )
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Add it to your .env file before running."
        )

    dataset_path = Path(args.dataset_file)
    accepted = load_existing(dataset_path)
    seen = {canonical_key(row) for row in accepted}

    initial_target_count = count_target_rows(accepted, args.target_risk)
    target_total_added = args.add_examples
    added_total = 0

    print(f"Loaded {len(accepted)} existing examples.")
    print(f"Current '{args.target_risk}' count: {initial_target_count}")
    print(f"Target additions: {target_total_added}")

    client = OpenAI(api_key=api_key)

    while added_total < target_total_added:
        remaining = target_total_added - added_total
        request_batch_size = min(args.batch_size, remaining)

        prompt = make_user_prompt(
            dataset_rows=accepted,
            target_risk=args.target_risk,
            batch_size=request_batch_size,
        )

        try:
            payload = call_model(
                client=client,
                model=args.model,
                prompt=prompt,
                temperature=args.temperature,
            )
        except Exception as exc:
            print(f"Generation call failed: {exc}")
            time.sleep(max(args.sleep_seconds, 3.0))
            continue

        raw_examples = payload.get("examples", [])
        normalized = normalize_generated(
            raw_examples=raw_examples,
            start_idx=len(accepted),
            target_risk=args.target_risk,
        )

        added_this_batch = 0
        for row in normalized:
            key = canonical_key(row)
            if key in seen:
                continue

            seen.add(key)
            accepted.append(row)
            added_total += 1
            added_this_batch += 1

            if added_total >= target_total_added:
                break

        write_jsonl(dataset_path, accepted)

        current_target_count = count_target_rows(accepted, args.target_risk)
        print(
            f"Added {added_this_batch} new '{args.target_risk}' examples. "
            f"Progress: {added_total}/{target_total_added}. "
            f"Dataset total: {len(accepted)}. "
            f"Current target count: {current_target_count}."
        )

        time.sleep(args.sleep_seconds)

    final_target_count = count_target_rows(accepted, args.target_risk)
    print("-" * 72)
    print(f"Targeted augmentation complete for '{args.target_risk}'.")
    print(f"Final dataset size: {len(accepted)}")
    print(f"'{args.target_risk}' count: {initial_target_count} -> {final_target_count}")
    print(f"Saved updated dataset to: {dataset_path}")


if __name__ == "__main__":
    main()