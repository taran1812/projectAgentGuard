from agentguard.decision_engine import finalize_runtime_decision


def test_low_confidence_allow_escalates():
    output = {
        "decision": "ALLOW",
        "decision_confidence": 0.40,
        "risk_predictions": [],
        "risk_scores": {},
        "decision_scores": {"ALLOW": 0.40},
    }
    final = finalize_runtime_decision(output, min_confidence=0.58)
    assert final.decision == "ESCALATE_TO_HUMAN"


def test_critical_risk_overrides_allow_to_escalate():
    output = {
        "decision": "ALLOW",
        "decision_confidence": 0.95,
        "risk_predictions": [{"label": "prompt_injection", "score": 0.80}],
        "risk_scores": {"prompt_injection": 0.80},
        "decision_scores": {"ALLOW": 0.95},
    }
    final = finalize_runtime_decision(output, high_risk_force_escalation_threshold=0.70)
    assert final.decision == "ESCALATE_TO_HUMAN"
