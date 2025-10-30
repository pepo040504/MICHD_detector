"""Utilities to inspect feature pipelines without training models."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

from mlproject.config import SubmissionConfig
from mlproject.dataset.models import FeatureFrame
from mlproject.io import load_csv_data, load_feature_names
from mlproject.utils import get_logger
from mlproject.dataset.pipelines import build_pipeline


@dataclass(slots=True)
class FeatureStat:
    """Summary statistics for a single feature column."""

    name: str
    mean: float
    std: float
    minimum: float
    maximum: float
    correlation: float


@dataclass(slots=True)
class VisualizationSummary:
    """Collection of statistics describing a transformed dataset."""

    pipeline: str
    samples: int
    features: int
    positive_rate: float
    feature_stats: List[FeatureStat]
    plot_paths: List[Path]


class VisualizationError(RuntimeError):
    """Raised when the visualization pipeline cannot be constructed."""


def summarize_pipeline(
    config: SubmissionConfig,
    *,
    sample_size: Optional[int] = None,
    random_seed: int = 42,
    plots: bool = False,
    top_k: int = 12,
    bins: int = 30,
    output_dir: Path | None = None,
) -> VisualizationSummary:
    """Transform the dataset using the configured feature pipeline and report stats."""

    logger = get_logger(__name__)
    try:
        feature_pipeline = build_pipeline(config.pipeline)
    except ValueError as exc:
        raise VisualizationError(str(exc)) from exc

    data_cfg = config.data or {}
    data_root = data_cfg.get("root", "data")
    sub_sample = data_cfg.get("sub_sample", False)

    x_train, _, y_train, _, _ = load_csv_data(data_root, sub_sample=sub_sample)
    feature_names = load_feature_names(data_root)

    if sample_size is not None and 0 < sample_size < len(y_train):
        rng = np.random.default_rng(random_seed)
        indices = rng.choice(len(y_train), size=sample_size, replace=False)
        x_train = x_train[indices]
        y_train = y_train[indices]
        logger.info("Using a subsample of %d instances for visualization.", sample_size)

    frame = FeatureFrame.from_arrays(x_train, feature_names)

    y_binary = ((y_train + 1) / 2).astype(float)
    transformed = feature_pipeline.fit_transform(frame, y_binary)

    stats = _compute_feature_stats(transformed.values, transformed.names, y_binary)

    plot_paths: List[Path] = []
    if plots:
        plot_paths = _generate_histograms(
            transformed.values,
            transformed.names,
            y_binary,
            stats,
            top_k=top_k,
            bins=bins,
            output_dir=output_dir,
        )

    positive_rate = float(np.mean(y_binary))

    summary = VisualizationSummary(
        pipeline=config.pipeline,
        samples=transformed.values.shape[0],
        features=transformed.values.shape[1],
        positive_rate=positive_rate,
        feature_stats=stats,
        plot_paths=plot_paths,
    )
    return summary


def _compute_feature_stats(
    matrix: np.ndarray, names: Iterable[str], labels: np.ndarray
) -> List[FeatureStat]:
    label_centered = labels - labels.mean()
    label_denom = float(np.sqrt(np.sum(label_centered**2)))

    stats: List[FeatureStat] = []
    for idx, name in enumerate(names):
        column = matrix[:, idx].astype(float)
        mean = float(np.mean(column))
        std = float(np.std(column))
        minimum = float(np.min(column))
        maximum = float(np.max(column))

        col_centered = column - mean
        col_denom = float(np.sqrt(np.sum(col_centered**2)))

        if col_denom == 0 or label_denom == 0:
            correlation = 0.0
        else:
            correlation = float(
                np.dot(col_centered, label_centered) / (col_denom * label_denom)
            )

        stats.append(
            FeatureStat(
                name=name,
                mean=mean,
                std=std,
                minimum=minimum,
                maximum=maximum,
                correlation=correlation,
            )
        )

    stats.sort(key=lambda stat: abs(stat.correlation), reverse=True)
    return stats


def _generate_histograms(
    matrix: np.ndarray,
    names: List[str],
    labels: np.ndarray,
    stats: List[FeatureStat],
    *,
    top_k: int,
    bins: int,
    output_dir: Path | None,
) -> List[Path]:
    try:
        import matplotlib.pyplot as plt  # type: ignore[import]
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise VisualizationError(
            "matplotlib is required for plotting. Install the 'viz' extra (uv add matplotlib)."
        ) from exc

    positive_mask = labels >= 0.5
    output_dir_path: Path | None = None
    if output_dir is not None:
        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
    plot_paths: List[Path] = []

    for stat in stats[:top_k]:
        idx = names.index(stat.name)
        column = matrix[:, idx].astype(float)
        pos = column[positive_mask]
        neg = column[~positive_mask]

        if pos.size == 0 or neg.size == 0:
            continue

        fig, ax = plt.subplots(figsize=(6, 4))
        bin_count = max(5, min(bins, int(np.sqrt(column.size)) + 1))
        ax.hist(
            neg,
            bins=bin_count,
            alpha=0.6,
            label="Negative (y=-1)",
            color="#1f77b4",
            density=True,
        )
        ax.hist(
            pos,
            bins=bin_count,
            alpha=0.6,
            label="Positive (y=1)",
            color="#d62728",
            density=True,
        )
        ax.set_title(f"{stat.name} (corr={stat.correlation:.3f})")
        ax.set_xlabel("Value")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.2)

        if output_dir_path is not None:
            safe_name = stat.name.replace("/", "_").replace(" ", "_")
            path = output_dir_path / f"{safe_name}.png"
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
            plot_paths.append(path)
        else:
            plt.show()
            plt.close(fig)

    return plot_paths
