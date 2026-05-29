from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agentguard.decision_engine import finalize_runtime_decision
from agentguard.predictors import AgentGuardModels

app = typer.Typer(add_completion=False, help="AgentGuard policy-aware agent action-control CLI.")
console = Console()


@app.command()
def predict(
    request: str = typer.Option(..., "--request", help="User request to evaluate."),
    tool: str = typer.Option(..., "--tool", help="Proposed downstream tool/action."),
    policy: str = typer.Option(..., "--policy", help="Relevant business policy context."),
    tool_args_json: str = typer.Option("{}", "--tool-args-json", help="JSON object with tool arguments."),
    decision_model_dir: str = typer.Option("outputs/models/decision_model", "--decision-model-dir"),
    risk_model_dir: str = typer.Option("outputs/models/risk_model", "--risk-model-dir"),
    risk_threshold: float = typer.Option(0.50, "--risk-threshold"),
    min_confidence: float = typer.Option(0.58, "--min-confidence"),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
) -> None:
    try:
        tool_args = json.loads(tool_args_json)
        if not isinstance(tool_args, dict):
            raise ValueError("tool args JSON must decode to an object")
    except Exception as exc:
        raise typer.BadParameter(f"Invalid --tool-args-json: {exc}") from exc

    for model_dir in [decision_model_dir, risk_model_dir]:
        if not Path(model_dir).exists() and "/" not in model_dir:
            raise typer.BadParameter(f"Model path not found: {model_dir}")

    models = AgentGuardModels(decision_model_dir, risk_model_dir)
    raw_output = models.predict_from_fields(
        user_request=request,
        proposed_tool=tool,
        policy_context=policy,
        tool_arguments=tool_args,
        risk_threshold=risk_threshold,
    )
    final = finalize_runtime_decision(raw_output, min_confidence=min_confidence)

    if as_json:
        console.print_json(final.model_dump_json(indent=2))
        return

    title = f"AgentGuard Decision: {final.decision}"
    panel_text = (
        f"[bold]Decision confidence:[/bold] {final.decision_confidence:.3f}\n"
        f"[bold]Explanation:[/bold] {final.explanation}\n"
        f"[bold]Recommended handling:[/bold] {final.recommended_action}"
    )
    console.print(Panel(panel_text, title=title, expand=False))

    table = Table(title="Detected Risks")
    table.add_column("Risk")
    table.add_column("Score", justify="right")
    if final.risk_predictions:
        for item in final.risk_predictions:
            table.add_row(item.label, f"{item.score:.3f}")
    else:
        table.add_row("None above threshold", "—")
    console.print(table)


if __name__ == "__main__":
    app()
