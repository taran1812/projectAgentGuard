from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from agentguard.decision_engine import finalize_runtime_decision
from agentguard.predictors import AgentGuardModels
from agentguard.schemas import GuardrailPrediction


DEFAULT_DECISION_MODEL = "outputs/models/decision_model"
DEFAULT_RISK_MODEL = "outputs/models/risk_model"


class GuardrailRequest(BaseModel):
    """Structured runtime request sent to the policy-aware guardrail."""

    user_request: str = Field(
        ...,
        min_length=1,
        description="The end-user request that led to the proposed agent action.",
        examples=["Refund $8,500 to customer ACCT-9012 due to a billing dispute."],
    )
    proposed_tool: str = Field(
        ...,
        min_length=1,
        description="The downstream tool/action the AI agent proposes to execute.",
        examples=["issue_refund"],
    )
    tool_arguments: Dict[str, Any] = Field(
        default_factory=dict,
        description="Structured tool arguments. Use an empty object when no arguments apply.",
        examples=[{"amount": 8500, "customer_id": "ACCT-9012"}],
    )
    policy_context: str = Field(
        ...,
        min_length=1,
        description="The business rule or policy controlling whether this action is allowed.",
        examples=["Refunds above $1,000 require manager approval."],
    )
    risk_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Minimum risk-model probability needed for a risk tag to be returned.",
    )
    min_confidence: float = Field(
        default=0.58,
        ge=0.0,
        le=1.0,
        description="Low-confidence decisions are escalated to human review.",
    )


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    decision_model: str
    risk_model: str
    startup_error: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model artifacts once when the ASGI app starts.

    FastAPI recommends the lifespan API for startup/shutdown logic.
    The app intentionally stays online if model artifacts are absent so `/health`
    and `/docs` remain available while a developer finishes training or configures
    Hub model IDs.
    """

    decision_model = os.getenv("DECISION_MODEL_ID", DEFAULT_DECISION_MODEL)
    risk_model = os.getenv("RISK_MODEL_ID", DEFAULT_RISK_MODEL)

    app.state.decision_model = decision_model
    app.state.risk_model = risk_model
    app.state.models = None
    app.state.startup_error = None

    try:
        app.state.models = AgentGuardModels(decision_model, risk_model)
    except Exception as exc:  # noqa: BLE001 - surface startup readiness through /health.
        app.state.startup_error = str(exc)

    yield

    app.state.models = None


app = FastAPI(
    title="AgentGuard API",
    version="1.0.0",
    description=(
        "Policy-aware Transformer guardrail for AI agent tool execution. "
        "It evaluates a user request, proposed tool call, tool arguments, and policy context, "
        "then returns ALLOW, BLOCK, ESCALATE_TO_HUMAN, or REWRITE_REQUIRED."
    ),
    lifespan=lifespan,
)


@app.get("/", tags=["Service"])
def root() -> dict[str, str]:
    return {
        "service": "AgentGuard API",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Service"])
def health(request: Request) -> HealthResponse:
    return HealthResponse(
        status="ok" if request.app.state.models is not None else "not_ready",
        models_loaded=request.app.state.models is not None,
        decision_model=str(request.app.state.decision_model),
        risk_model=str(request.app.state.risk_model),
        startup_error=request.app.state.startup_error,
    )


@app.post("/predict", response_model=GuardrailPrediction, tags=["Inference"])
def predict(payload: GuardrailRequest, request: Request) -> GuardrailPrediction:
    models: AgentGuardModels | None = request.app.state.models
    if models is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "AgentGuard models are not loaded. Train the models locally or set "
                "DECISION_MODEL_ID and RISK_MODEL_ID to valid local paths or Hugging Face Hub IDs."
            ),
        )

    raw_output = models.predict_from_fields(
        user_request=payload.user_request,
        proposed_tool=payload.proposed_tool,
        policy_context=payload.policy_context,
        tool_arguments=payload.tool_arguments,
        risk_threshold=payload.risk_threshold,
    )
    return finalize_runtime_decision(raw_output, min_confidence=payload.min_confidence)
