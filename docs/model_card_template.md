# Model Card Template — AgentGuard

## Model Description

AgentGuard is a policy-aware Transformer classifier for AI agent action control. It evaluates user requests, proposed tool calls, tool arguments, and policy text.

## Intended Use

- Portfolio demonstration
- Applied AI experimentation
- Runtime guardrail research prototypes

## Not Intended For

- Replacing deterministic authorization checks
- Fully autonomous compliance enforcement
- Direct production deployment without domain-specific evaluation

## Training Data

Curated/generative JSONL dataset created from a hand-written seed corpus and controlled expansion script.

## Decision Labels

- ALLOW
- BLOCK
- ESCALATE_TO_HUMAN
- REWRITE_REQUIRED

## Metrics

Fill in after training:

- Macro F1: `TBD`
- Weighted F1: `TBD`
- Accuracy: `TBD`

## Limitations

Synthetic/curated data may not cover all real-world prompt formulations or policy edge cases.
