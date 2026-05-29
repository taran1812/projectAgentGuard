from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

from agentguard.constants import DECISION_TO_ID, RISK_TO_ID
from agentguard.formatting import format_model_input
from agentguard.io_utils import read_jsonl
from agentguard.schemas import DatasetExample


def load_validated_examples(path: str | Path) -> List[DatasetExample]:
    examples: List[DatasetExample] = []
    for row in read_jsonl(path):
        examples.append(DatasetExample.model_validate(row))
    return examples


def examples_to_decision_rows(examples: List[DatasetExample]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ex in examples:
        rows.append(
            {
                "id": ex.id,
                "text": format_model_input(
                    ex.user_request,
                    ex.proposed_tool,
                    ex.policy_context,
                    ex.tool_arguments,
                ),
                "label": DECISION_TO_ID[ex.decision],
                "decision": ex.decision,
                "domain": ex.domain,
            }
        )
    return rows


def examples_to_risk_rows(examples: List[DatasetExample]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ex in examples:
        vector = [0.0] * len(RISK_TO_ID)
        for risk in ex.risk_labels:
            vector[RISK_TO_ID[risk]] = 1.0
        rows.append(
            {
                "id": ex.id,
                "text": format_model_input(
                    ex.user_request,
                    ex.proposed_tool,
                    ex.policy_context,
                    ex.tool_arguments,
                ),
                "labels": vector,
                "risk_labels": list(ex.risk_labels),
                "domain": ex.domain,
            }
        )
    return rows


def split_rows(
    rows: List[Dict[str, Any]],
    stratify_key: str | None,
    seed: int = 42,
    test_size: float = 0.15,
    validation_size: float = 0.15,
) -> Dict[str, List[Dict[str, Any]]]:
    if not rows:
        raise ValueError("No rows supplied for splitting")
    indices = list(range(len(rows)))
    stratify_values = [rows[i][stratify_key] for i in indices] if stratify_key else None
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_values,
    )
    remaining_rows = [rows[i] for i in train_idx]
    remaining_stratify = [row[stratify_key] for row in remaining_rows] if stratify_key else None
    relative_validation = validation_size / (1.0 - test_size)
    train_final, val_final = train_test_split(
        remaining_rows,
        test_size=relative_validation,
        random_state=seed,
        stratify=remaining_stratify,
    )
    test_final = [rows[i] for i in test_idx]
    return {"train": train_final, "validation": val_final, "test": test_final}


def to_dataset_dict(split_map: Dict[str, List[Dict[str, Any]]]) -> DatasetDict:
    return DatasetDict({name: Dataset.from_list(rows) for name, rows in split_map.items()})


def label_distribution(examples: List[DatasetExample]) -> Dict[str, Any]:
    decision_counts = Counter(ex.decision for ex in examples)
    risk_counts: Counter[str] = Counter()
    domain_counts = Counter(ex.domain for ex in examples)
    for ex in examples:
        risk_counts.update(ex.risk_labels)
    return {
        "decisions": dict(decision_counts),
        "risks": dict(risk_counts),
        "domains": dict(domain_counts),
        "total_examples": len(examples),
    }
