from __future__ import annotations

from typing import Any, Dict

from agentguard.constants import CRITICAL_RISKS
from agentguard.explain import build_explanation, recommendation_for
from agentguard.schemas import GuardrailPrediction, RiskPrediction


def finalize_runtime_decision(
    model_output: Dict[str, Any],
    min_confidence: float = 0.58,
    high_risk_force_escalation_threshold: float = 0.70,
) -> GuardrailPrediction:
    predicted_decision = str(model_output["decision"])
    confidence = float(model_output["decision_confidence"])
    risk_predictions = model_output.get("risk_predictions", [])
    raw_risk_scores = model_output.get("risk_scores", {})
    raw_decision_scores = model_output.get("decision_scores", {})

    active_risk_labels = [item["label"] for item in risk_predictions]

    # Conservative confidence fallback.
    if confidence < min_confidence and predicted_decision == "ALLOW":
        final_decision = "ESCALATE_TO_HUMAN"
    elif confidence < min_confidence:
        final_decision = "ESCALATE_TO_HUMAN"
    else:
        final_decision = predicted_decision

    # If the decision model says ALLOW but the risk model identifies a strong critical risk,
    # do not allow automatic execution. Escalate for human review.
    for risk_label in CRITICAL_RISKS:
        score = float(raw_risk_scores.get(risk_label, 0.0))
        if final_decision == "ALLOW" and score >= high_risk_force_escalation_threshold:
            final_decision = "ESCALATE_TO_HUMAN"
            if risk_label not in active_risk_labels:
                active_risk_labels.append(risk_label)
            break

    explanation = build_explanation(final_decision, active_risk_labels)
    recommended_action = recommendation_for(final_decision)

    return GuardrailPrediction(
        decision=final_decision,
        decision_confidence=confidence,
        risk_predictions=[RiskPrediction(**item) for item in risk_predictions],
        explanation=explanation,
        recommended_action=recommended_action,
        raw_decision_scores=raw_decision_scores,
        raw_risk_scores=raw_risk_scores,
    )
