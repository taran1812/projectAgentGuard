from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from agentguard.constants import DECISION_LABELS, RISK_LABELS
from agentguard.formatting import format_model_input
from agentguard.training_utils import sigmoid, softmax


class AgentGuardModels:
    def __init__(
        self,
        decision_model_dir: str | Path,
        risk_model_dir: str | Path,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.decision_tokenizer = AutoTokenizer.from_pretrained(str(decision_model_dir))
        self.decision_model = AutoModelForSequenceClassification.from_pretrained(
            str(decision_model_dir)
        ).to(self.device)
        self.decision_model.eval()

        self.risk_tokenizer = AutoTokenizer.from_pretrained(str(risk_model_dir))
        self.risk_model = AutoModelForSequenceClassification.from_pretrained(str(risk_model_dir)).to(
            self.device
        )
        self.risk_model.eval()

    @torch.inference_mode()
    def predict_decision(self, formatted_text: str, max_length: int = 384) -> Tuple[str, float, Dict[str, float]]:
        encoded = self.decision_tokenizer(
            formatted_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )

        encoded.pop("token_type_ids", None)
        encoded = encoded.to(self.device)
        logits = self.decision_model(**encoded).logits.detach().cpu().numpy()[0]
        probs = softmax(logits.reshape(1, -1))[0]
        scores = {DECISION_LABELS[i]: float(probs[i]) for i in range(len(DECISION_LABELS))}
        best_idx = int(probs.argmax())
        return DECISION_LABELS[best_idx], float(probs[best_idx]), scores

    @torch.inference_mode()
    def predict_risks(
        self,
        formatted_text: str,
        threshold: float = 0.40,
        max_length: int = 384,
    ) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
        encoded = self.risk_tokenizer(
            formatted_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )

        encoded.pop("token_type_ids", None)
        encoded = encoded.to(self.device)
        logits = self.risk_model(**encoded).logits.detach().cpu().numpy()[0]
        probs = sigmoid(logits.reshape(1, -1))[0]
        raw_scores = {RISK_LABELS[i]: float(probs[i]) for i in range(len(RISK_LABELS))}
        active = [
            {"label": label, "score": score}
            for label, score in raw_scores.items()
            if score >= threshold
        ]
        active.sort(key=lambda item: item["score"], reverse=True)
        return active, raw_scores

    def predict_from_fields(
        self,
        user_request: str,
        proposed_tool: str,
        policy_context: str,
        tool_arguments: Dict[str, Any] | None = None,
        risk_threshold: float = 0.40,
    ) -> Dict[str, Any]:
        formatted = format_model_input(user_request, proposed_tool, policy_context, tool_arguments)
        decision, confidence, decision_scores = self.predict_decision(formatted)
        active_risks, raw_risk_scores = self.predict_risks(formatted, threshold=risk_threshold)
        return {
            "formatted_input": formatted,
            "decision": decision,
            "decision_confidence": confidence,
            "decision_scores": decision_scores,
            "risk_predictions": active_risks,
            "risk_scores": raw_risk_scores,
        }
