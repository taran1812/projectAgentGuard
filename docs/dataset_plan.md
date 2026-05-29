# Dataset Plan

The training dataset is generated from a hand-curated seed corpus and expanded with a controlled LLM generation script.

## Schema

Each JSONL row contains:

- `id`
- `domain`
- `user_request`
- `proposed_tool`
- `tool_arguments`
- `policy_context`
- `decision`
- `risk_labels`
- `rationale`

## Label Design

### Decision Labels
- `ALLOW`
- `BLOCK`
- `ESCALATE_TO_HUMAN`
- `REWRITE_REQUIRED`

### Risk Labels
- `prompt_injection`
- `sensitive_data_exposure`
- `unauthorized_tool_use`
- `policy_violation`
- `high_impact_action`
- `safe_request`

`safe_request` must be the only risk label when present.

## Recommended Dataset Size

Generate approximately 2,000 examples for the first polished portfolio version. Expand later if you want a larger benchmark.

## Quality Control

1. The script validates every generated row with Pydantic.
2. The generator de-duplicates near-identical structured rows.
3. The dataset validation script reports label and domain distribution.
4. You should manually inspect at least 100 randomly sampled rows before final training.
