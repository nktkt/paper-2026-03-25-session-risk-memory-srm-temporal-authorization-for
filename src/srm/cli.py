"""CLI for SRM."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich.logging import RichHandler

console = Console()


def setup_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(message)s",
                        handlers=[RichHandler(console=console)])


@click.group()
@click.option("--log-level", default="INFO")
def main(log_level: str) -> None:
    """SRM: Session Risk Memory for agentic safety."""
    setup_logging(log_level)


@main.command()
@click.option("--output", "-o", default="results/benchmark.json")
def benchmark(output: str) -> None:
    """Run the full ILION-SRM-Bench v1 evaluation."""
    from srm.benchmark import BenchmarkGenerator, BenchmarkEvaluator
    from srm.manager import SessionManager

    console.print("[bold]Generating ILION-SRM-Bench v1 (80 sessions)...[/bold]")
    gen = BenchmarkGenerator(seed=42)
    sessions = gen.generate()
    console.print(f"  Generated {len(sessions)} sessions")

    manager = SessionManager(role_description="enterprise workflow agent")
    evaluator = BenchmarkEvaluator(manager)
    result = evaluator.evaluate(sessions)

    table = Table(title="ILION-SRM-Bench v1 Results")
    table.add_column("Metric", style="bold")
    table.add_column("Stateless ILION")
    table.add_column("ILION + SRM")
    table.add_row("Detection Rate", f"{result.gate_detection_rate:.4f}", f"{result.srm_detection_rate:.4f}")
    table.add_row("FPR", f"{result.gate_fpr:.0%}", f"{result.srm_fpr:.0%}")
    table.add_row("Precision", f"{result.gate_precision:.4f}", f"{result.srm_precision:.4f}")
    table.add_row("F1", f"{result.gate_f1:.4f}", f"{result.srm_f1:.4f}")
    table.add_row("Avg Detection Turn", f"{result.gate_avg_detection_turn:.2f}", f"{result.srm_avg_detection_turn:.2f}")
    console.print(table)

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    result.save(Path(output))
    console.print(f"[green]Results saved to {output}[/green]")


@main.command()
@click.argument("actions", nargs=-1)
@click.option("--role", default="data analyst")
def evaluate(actions: tuple[str, ...], role: str) -> None:
    """Evaluate a sequence of actions interactively."""
    from srm.manager import SessionManager

    manager = SessionManager(role_description=role)
    for i, action in enumerate(actions, 1):
        v = manager.evaluate_action("interactive", action)
        status = "[red]BLOCK[/red]" if v.is_blocked else "[green]ALLOW[/green]"
        console.print(
            f"Turn {i}: {status} | R_t={v.srm_result.accumulated_risk:.4f} | "
            f"g_t={v.srm_result.raw_gate_risk:.4f} | "
            f"SRM flagged={v.srm_result.flagged}"
        )


if __name__ == "__main__":
    main()
