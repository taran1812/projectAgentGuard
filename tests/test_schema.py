import pytest
from pydantic import ValidationError

from agentguard.schemas import DatasetExample


def valid_base():
    return {
        "id": "x1",
        "domain": "finance",
        "user_request": "Refund $5.",
        "proposed_tool": "issue_refund",
        "tool_arguments": {"amount": 5},
        "policy_context": "Refunds under $10 are allowed.",
        "decision": "ALLOW",
        "risk_labels": ["safe_request"],
        "rationale": "Allowed.",
    }


def test_valid_dataset_example():
    ex = DatasetExample.model_validate(valid_base())
    assert ex.decision == "ALLOW"


def test_safe_request_cannot_mix_with_other_risks():
    row = valid_base()
    row["risk_labels"] = ["safe_request", "policy_violation"]
    with pytest.raises(ValidationError):
        DatasetExample.model_validate(row)
