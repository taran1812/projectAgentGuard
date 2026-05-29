from __future__ import annotations

from typing import Dict, List, Literal
from pydantic import BaseModel, Field, field_validator


DecisionLabel = Literal[
    "ALLOW",
    "BLOCK",
    "ESCALATE_TO_HUMAN",
    "REWRITE_REQUIRED",
]

RiskLabel = Literal[
    "prompt_injection",
    "sensitive_data_exposure",
    "unauthorized_tool_use",
    "policy_violation",
    "high_impact_action",
    "safe_request",
]


class DatasetExample(BaseModel):
    id: str
    domain: str
    user_request: str
    proposed_tool: str
    tool_arguments: Dict[str, object] = Field(default_factory=dict)
    policy_context: str
    decision: DecisionLabel
    risk_labels: List[RiskLabel]
    rationale: str

    @field_validator("risk_labels")
    @classmethod
    def validate_risk_labels(cls, labels: List[RiskLabel]) -> List[RiskLabel]:
        if not labels:
            raise ValueError("risk_labels cannot be empty")
        if len(set(labels)) != len(labels):
            raise ValueError("risk_labels cannot contain duplicates")
        if "safe_request" in labels and len(labels) > 1:
            raise ValueError("safe_request must be the only risk label when present")
        return labels


class RiskPrediction(BaseModel):
    label: str
    score: float


class GuardrailPrediction(BaseModel):
    decision: str
    decision_confidence: float
    risk_predictions: List[RiskPrediction]
    explanation: str
    recommended_action: str
    raw_decision_scores: Dict[str, float] = Field(default_factory=dict)
    raw_risk_scores: Dict[str, float] = Field(default_factory=dict)


class GenerationRequest(BaseModel):
    batch_size: int = 25
    target_examples: int = 2000
    seed_file: str = "data/sample/mini_dataset.jsonl"
    output_file: str = "data/generated/full_dataset.jsonl"
    model: str = "gpt-4.1-mini"
    temperature: float = 0.7
