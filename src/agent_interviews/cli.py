from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import typer

from agent_interviews.models import load_config

app = typer.Typer(name="agent-interviews", no_args_is_help=True)


@app.command()
def run(
    config_path: Path = typer.Argument(
        ..., help="Path to the experiment YAML configuration file."
    ),
    output_dir: str | None = typer.Option(
        None, "--output-dir", "-o", help="Override the output directory."
    ),
    max_concurrency: int | None = typer.Option(
        None, "--max-concurrency", "-c", help="Override max concurrency."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Validate config and print summary without running."
    ),
) -> None:
    """Run an AI-to-AI interview experiment."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = load_config(config_path)

    if output_dir is not None:
        config.output_dir = output_dir
    if max_concurrency is not None:
        config.max_concurrency = max_concurrency

    if dry_run:
        typer.echo("Configuration valid.")
        typer.echo(f"  Interviewer: {config.interviewer.provider.model}")
        typer.echo(f"  Interviewee: {config.interviewee.provider.model}")
        typer.echo(f"  Num interviews: {config.num_interviews}")
        typer.echo(f"  Max concurrency: {config.max_concurrency}")
        typer.echo(f"  Max turns: {config.max_turns}")
        typer.echo(f"  Output dir: {config.output_dir}")
        return

    from agent_interviews.runner import run_experiment

    results = asyncio.run(run_experiment(config))

    succeeded = sum(1 for r in results if r.end_reason != "error")
    failed = sum(1 for r in results if r.end_reason == "error")
    typer.echo(f"\nDone. {succeeded} succeeded, {failed} failed.")
