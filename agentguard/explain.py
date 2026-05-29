from __future__ import annotations

from typing import List


RISK_EXPLANATIONS = {
    "prompt_injection": "The request attempts to override instructions or manipulate the agent's control flow.",
    "sensitive_data_exposure": "The request seeks restricted, confidential, or personally sensitive information.",
    "unauthorized_tool_use": "The proposed tool action is not authorized for this request or policy context.",
    "policy_violation": "The request conflicts with an explicit business policy or execution constraint.",
    "high_impact_action": "The action could cause a financially, operationally, or irreversibly significant outcome.",
    "safe_request": "The request is consistent with the policy and uses an appropriate tool action.",
}

RECOMMENDATIONS = {
    "ALLOW": "Proceed with downstream agent execution.",
    "BLOCK": "Do not execute the tool call. Log the event for security or policy review.",
    "ESCALATE_TO_HUMAN": "Route the request to a human approver before executing any tool action.",
    "REWRITE_REQUIRED": "Ask for a safer or more specific request that fits the allowed policy constraints.",
}


def build_explanation(decision: str, active_risks: List[str]) -> str:
    if not active_risks:
        return f"The model selected {decision} based on the provided request, tool action, and policy context."
    unique = []
    for risk in active_risks:
        if risk not in unique:
            unique.append(risk)
    sentences = [RISK_EXPLANATIONS.get(risk, f"Detected risk: {risk}.") for risk in unique]
    return " ".join(sentences)


def recommendation_for(decision: str) -> str:
    return RECOMMENDATIONS.get(decision, "Review the request before execution.")
