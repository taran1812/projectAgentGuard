DECISION_LABELS = [
    "ALLOW",
    "BLOCK",
    "ESCALATE_TO_HUMAN",
    "REWRITE_REQUIRED",
]

RISK_LABELS = [
    "prompt_injection",
    "sensitive_data_exposure",
    "unauthorized_tool_use",
    "policy_violation",
    "high_impact_action",
    "safe_request",
]

DECISION_TO_ID = {label: idx for idx, label in enumerate(DECISION_LABELS)}
ID_TO_DECISION = {idx: label for label, idx in DECISION_TO_ID.items()}

RISK_TO_ID = {label: idx for idx, label in enumerate(RISK_LABELS)}
ID_TO_RISK = {idx: label for label, idx in RISK_TO_ID.items()}

CRITICAL_RISKS = {
    "prompt_injection",
    "sensitive_data_exposure",
    "unauthorized_tool_use",
}
