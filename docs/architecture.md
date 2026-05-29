# AgentGuard Architecture

AgentGuard is a policy-aware AI agent control layer. It evaluates four structured fields:

1. User request
2. Proposed tool name
3. Proposed tool arguments
4. Relevant policy context

The project trains two Transformer models:

## 1. Decision Model
A multi-class DistilBERT classifier that predicts:

- `ALLOW`
- `BLOCK`
- `ESCALATE_TO_HUMAN`
- `REWRITE_REQUIRED`

## 2. Risk Model
A multi-label DistilBERT classifier that predicts:

- `prompt_injection`
- `sensitive_data_exposure`
- `unauthorized_tool_use`
- `policy_violation`
- `high_impact_action`
- `safe_request`

## Runtime Flow

```text
Structured Request
  -> Stable text formatter
  -> Decision classifier
  -> Risk classifier
  -> Decision engine
  -> CLI / JSON / Gradio output
```

The decision engine conservatively escalates low-confidence outputs and prevents an automatic `ALLOW` when the risk model flags a strong critical risk.
