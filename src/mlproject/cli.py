"""Typer-based command line for project pipelines."""

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Optional

import typer

from mlproject.config import ConfigError, load_best_config, parse_assignments
from mlproject.workflows.tuning import TuningError, tune_hyperparameters
from mlproject.dataset.pipelines import list_pipelines
from mlproject.workflows.runner import execute_submission
from mlproject.workflows.visualization import (
    VisualizationError,
    summarize_pipeline,
)

app = typer.Typer(help="Run training and inspection commands for the ML project.")


@app.command()
def run(
    pipeline: Optional[str] = typer.Option(
        None, help="Name of the pipeline to execute. Defaults to config value."
    ),
    model: Optional[str] = typer.Option(
        None, help="Name of the model class to use. Defaults to config value."
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Path to a configuration JSON file. Defaults to configs/best.json.",
    ),
    output_path: Optional[Path] = typer.Option(
        None,
        "--output",
        help="Optional path for the generated submission CSV.",
    ),
    set_override: Optional[list[str]] = typer.Option(
        None,
        "--set",
        help="Override configuration values (repeatable). Example: --set model_params.max_iters=500",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Skip writing submissions; useful for connectivity checks.",
    ),
) -> None:
    """Execute a pipeline/model pair and optionally write a submission file."""

    try:
        config = load_best_config(config_path)
    except ConfigError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    overrides = parse_assignments(set_override or [])
    if pipeline:
        overrides["pipeline"] = pipeline
    if model:
        overrides["model"] = model
    if output_path:
        overrides["submission.output_path"] = output_path.as_posix()

    if overrides:
        config = config.with_overrides(overrides)

    result = execute_submission(config, dry_run=dry_run)
    typer.secho(
        f"Pipeline '{result.pipeline}' with model '{result.model}' completed.",
        fg=typer.colors.GREEN,
    )
    if result.output_path:
        typer.echo(f"Submission saved to: {result.output_path}")
    if result.metrics:
        typer.echo(f"Metrics: {result.metrics}")


@app.command()
def tune(
    pipeline: Optional[str] = typer.Option(
        None, help="Name of the pipeline to evaluate. Defaults to config value."
    ),
    model: Optional[str] = typer.Option(
        None, help="Name of the model class to evaluate. Defaults to config value."
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Path to a configuration JSON file. Defaults to configs/best.json.",
    ),
    set_override: Optional[list[str]] = typer.Option(
        None,
        "--set",
        help="Override base configuration values (repeatable).",
    ),
    metric: Optional[str] = typer.Option(
        None,
        "--metric",
        help="Override the ranking metric (accuracy or f1).",
    ),
    strategy: Optional[str] = typer.Option(
        None,
        "--strategy",
        help="Validation strategy: holdout or kfold.",
    ),
    folds: Optional[int] = typer.Option(
        None,
        "--folds",
        min=2,
        help="Number of folds to use when --strategy=kfold.",
    ),
    top: Optional[int] = typer.Option(
        None,
        "--top",
        min=1,
        help="Override the number of top candidates to display.",
    ),
    output_csv: Optional[Path] = typer.Option(
        None,
        "--output-csv",
        help="Path to a CSV file to save tuning results incrementally.",
    ),
) -> None:
    """Evaluate hyperparameter combinations using a validation split."""

    try:
        config = load_best_config(config_path)
    except ConfigError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    overrides = parse_assignments(set_override or [])
    if pipeline:
        overrides["pipeline"] = pipeline
    if model:
        overrides["model"] = model
    if overrides:
        config = config.with_overrides(overrides)

    tuning_cfg = config.tuning or {}
    grid_cfg = tuning_cfg.get("grid", {})
    if not grid_cfg:
        typer.secho(
            "No hyperparameter grid defined. Add a 'tuning.grid' section to the configuration.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    # Flatten config-specified grid into dotted keys -> list of values
    grid_assignments: dict[str, list[object]] = {}
    _populate_grid_assignments("", grid_cfg, grid_assignments)
    if not grid_assignments:
        typer.secho(
            "Hyperparameter grid is empty after parsing configuration.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    # Build an explicit list of override dicts using itertools.product
    from itertools import product

    grid_keys = list(grid_assignments.keys())
    values_product = (
        product(*(grid_assignments[k] for k in grid_keys)) if grid_keys else [()]
    )
    overrides_list = [dict(zip(grid_keys, vals)) for vals in values_product]

    def _format_metric(value: float, std: float | None) -> str:
        if std is None:
            return f"{value:.4f}"
        std_value = float(std)
        if math.isnan(std_value):
            return f"{value:.4f}"
        return f"{value:.4f}±{std_value:.4f}"

    metric_name = (
        metric.strip().lower()
        if metric
        else str(tuning_cfg.get("metric", "f1")).strip().lower()
    )
    maximize = bool(tuning_cfg.get("maximize", True))
    supported_metrics = {"accuracy", "f1"}
    if metric_name not in supported_metrics:
        typer.secho(
            f"Unsupported metric '{metric_name}'. Supported: {', '.join(sorted(supported_metrics))}.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    strategy_name = (
        strategy.strip().lower()
        if strategy
        else str(tuning_cfg.get("strategy", "holdout")).strip().lower()
    )

    if not strategy_name:
        strategy_name = "holdout"
    supported_strategies = {"holdout", "kfold"}
    if strategy_name not in supported_strategies:
        typer.secho(
            f"Unsupported strategy '{strategy_name}'. Supported: holdout, kfold",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    if folds is not None and strategy_name == "holdout":
        typer.secho(
            "Ignoring --folds because the selected strategy is not 'kfold'.",
            fg=typer.colors.YELLOW,
        )
    source_folds = folds if folds is not None else tuning_cfg.get("folds")
    if strategy_name == "kfold":
        folds_value = int(source_folds) if source_folds is not None else 5
        if folds_value < 2:
            typer.secho(
                "Number of folds must be at least 2 when using k-fold validation.",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)
    else:
        folds_value = None

    top_n = int(top if top is not None else tuning_cfg.get("top", 5))
    if top_n < 1:
        typer.secho("Top must be at least 1.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    split_cfg = config.split or {}
    if strategy_name == "kfold":
        typer.echo(
            f"Validation strategy: k-fold (stratified, k={folds_value}, seed={split_cfg.get('seed', 42)})"
        )
    else:
        validation_ratio = float(split_cfg.get("validation_ratio", 0.2))
        typer.echo(
            f"Validation strategy: hold-out ({validation_ratio:.1%} validation, seed={split_cfg.get('seed', 42)})"
        )

    try:
        report = tune_hyperparameters(
            config,
            overrides_list,
            metric=metric_name,
            maximize=maximize,
            strategy=strategy_name,
            folds=folds_value,
            output_csv_path=output_csv,
        )
    except TuningError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if not report.results:
        typer.secho("No candidates were evaluated.", fg=typer.colors.YELLOW)
        return

    best = report.best
    best_score = best.metrics.get(metric_name, float("nan"))
    best_display = _format_metric(best_score, best.metrics.get(f"{metric_name}_std"))
    strategy_details = best.strategy
    if best.strategy == "kfold" and best.folds is not None:
        strategy_details = f"{best.strategy} (k={best.folds})"
    typer.secho(
        (
            f"Best {metric_name}: {best_display} "
            f"(pipeline={best.pipeline}, model={best.model}, strategy={strategy_details}, "
            f"params={best.model_params or {}})"
        ),
        fg=typer.colors.GREEN,
    )

    typer.echo("")
    typer.echo("Top candidates:")
    for idx, candidate in enumerate(report.results[:top_n], start=1):
        accuracy = candidate.metrics.get("accuracy", float("nan"))
        f1 = candidate.metrics.get("f1", float("nan"))
        metric_value = candidate.metrics.get(metric_name, float("nan"))
        typer.echo(
            f"{idx:>2}. {metric_name}={_format_metric(metric_value, candidate.metrics.get(f'{metric_name}_std'))} "
            f"(accuracy={_format_metric(accuracy, candidate.metrics.get('accuracy_std'))}, "
            f"f1={_format_metric(f1, candidate.metrics.get('f1_std'))}) "
            f"params={candidate.model_params or {}}"
        )


def _populate_grid_assignments(
    prefix: str, value: object, target: dict[str, list[object]]
) -> None:
    # Flatten nested mapping into dotted keys -> list of candidate values.
    # Accepts: a Mapping (recurse), a list/tuple of values, or a single value.
    # Use an explicit stack to avoid deep recursion and simplify logic.
    # no need to import chain; normalization is done inline

    stack: list[tuple[str, object]] = [(prefix, value)]
    while stack:
        cur_prefix, cur_value = stack.pop()
        if isinstance(cur_value, Mapping):
            for key, sub in cur_value.items():
                new_prefix = f"{cur_prefix}.{key}" if cur_prefix else str(key)
                stack.append((new_prefix, sub))
            continue

        # Normalize to list of values
        if isinstance(cur_value, (list, tuple)):
            values = list(cur_value)
        else:
            values = [cur_value]

        if not values:
            continue
        target[cur_prefix] = values


def main() -> None:
    """Entrypoint used by `uv run mlproject`."""

    app()


@app.command("pipelines")
def list_available_pipelines() -> None:
    """List registered pipelines and their class names."""

    typer.echo("Registered pipelines:")
    for name, builder in sorted(list_pipelines(), key=lambda item: item[0]):
        typer.echo(f" - {name}: {builder.__module__}.{builder.__name__}")


@app.command()
def visualize(
    pipeline: Optional[str] = typer.Option(
        None, help="Pipeline to inspect. Defaults to config value."
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Path to a configuration JSON file. Defaults to configs/best.json.",
    ),
    set_override: Optional[list[str]] = typer.Option(
        None,
        "--set",
        help="Override configuration values (repeatable). Example: --set model_params.gamma=0.05",
    ),
    sample_size: Optional[int] = typer.Option(
        None,
        "--sample-size",
        min=1,
        help="Randomly subsample this many training rows before visualizing.",
    ),
    plots: bool = typer.Option(
        False,
        "--plots/--no-plots",
        help="Generate histogram plots (requires matplotlib).",
    ),
    save_plots: bool = typer.Option(
        False,
        "--save-plots/--no-save-plots",
        help=(
            "When plotting, save to '--output-dir' (default: outputs/visualizations) "
            "instead of showing interactively."
        ),
    ),
    top_k: int = typer.Option(
        12,
        "--top-k",
        min=1,
        help="Number of top-correlated features to display (and plot).",
    ),
    bins: int = typer.Option(
        30,
        "--bins",
        min=5,
        help="Maximum number of histogram bins when plotting.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Directory where plots will be saved (defaults to outputs/visualizations).",
    ),
) -> None:
    """Inspect a feature pipeline without training a model."""

    try:
        config = load_best_config(config_path)
    except ConfigError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    overrides = parse_assignments(set_override or [])
    if pipeline:
        overrides["pipeline"] = pipeline
    if overrides:
        config = config.with_overrides(overrides)

    final_output_dir = None
    if plots and save_plots:
        final_output_dir = output_dir if output_dir else Path("outputs/visualizations")

    try:
        summary = summarize_pipeline(
            config,
            sample_size=sample_size,
            plots=plots,
            top_k=top_k,
            bins=bins,
            output_dir=final_output_dir,
        )
    except VisualizationError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    typer.secho(
        f"Pipeline '{summary.pipeline}' produced {summary.features} features from {summary.samples} samples "
        f"(positive rate {summary.positive_rate:.2%}).",
        fg=typer.colors.GREEN,
    )

    typer.echo("")
    typer.echo(
        f"Top {min(top_k, len(summary.feature_stats))} features by |correlation| with the label:"
    )
    for idx, stat in enumerate(summary.feature_stats[:top_k], start=1):
        typer.echo(
            f"{idx:>2}. {stat.name:<30} mean={stat.mean:>8.3f} std={stat.std:>8.3f} "
            f"min={stat.minimum:>8.3f} max={stat.maximum:>8.3f} corr={stat.correlation:>6.3f}"
        )

    if summary.plot_paths:
        typer.echo("")
        typer.echo("Saved plots:")
        for path in summary.plot_paths:
            typer.echo(f" - {path}")
    elif plots:
        typer.echo("")
        typer.echo("Plots displayed interactively.")
