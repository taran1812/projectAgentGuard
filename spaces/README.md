---
title: AgentGuard
emoji: 🛡️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "5.0.0"
python_version: "3.12"
app_file: app.py
pinned: false
---

# AgentGuard Space

This Space hosts the AgentGuard policy-aware AI agent guardrail demo.

Set these environment variables in the Space settings:

```text
DECISION_MODEL_ID=your-hf-username/agentguard-decision-distilbert
RISK_MODEL_ID=your-hf-username/agentguard-risk-distilbert