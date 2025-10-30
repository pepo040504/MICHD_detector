"""Utilities for hyperparameter tuning and validation evaluation."""

from concurrent.futures import as_completed, ProcessPoolExecutor
import csv
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Dict, List, Optional, Sequence, Tuple

from pathlib import Path
import numpy as np

from mlproject.config import SubmissionConfig
from mlproject.dataset.models import FeatureFrame
from mlproject.io import load_data_from_config
from mlproject.models import Model, resolve_model
from mlproject.models.utils import prepare_training_labels
from mlproject.dataset.pipelines import build_pipeline
from mlproject.utils import get_logger


class TuningError(RuntimeError):
    """Raised when hyperparameter tuning cannot be completed."""


@dataclass(slots=True)
class CandidateResult:
    """Result of a single configuration evaluation."""

    pipeline: str
    model: str
    model_params: Dict[str, object]
    metrics: Dict[str, float]
    score: float
    strategy: str
    folds: int | None


class CSVSerializer:
    """Incrementally serialize candidate evaluations to CSV.

    This helper appends one row per evaluated configuration. It is intentionally
    lightweight so we can stream results during long sweeps and still recover a
    partially filled CSV if the run is interrupted.

    Columns are laid out as:
      - model: model name string as resolved by the registry
      - param.<name>: one column per model hyperparameter key we observed across
        the base config and all overrides
      - metric.<name>: requested metrics (e.g., accuracy, f1, score)

    The file header is written once when the path did not exist before.
    """

    def __init__(
        self,
        model_param_keys: list[str],
        metric_keys: list[str],
        output_path: Path,
        logger,
    ) -> None:
        self.model_param_keys = sorted(model_param_keys)
        self.metric_keys = sorted(metric_keys)
        self.csv_file, self.csv_writer = None, None

        full_header = (
            ["model"]
            + [f"param.{param}" for param in self.model_param_keys]
            + [f"metric.{metric}" for metric in self.metric_keys]
        )
        try:
            file_exists = output_path.exists()
            self.csv_file = open(output_path, "a", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            if not file_exists:
                self.csv_writer.writerow(full_header)
                self.csv_file.flush()
        except IOError as exc:
            logger.error("Could not open CSV file for writing: %s", exc)
            self.csv_file, self.csv_writer = None, None

    def write_result(self, result: CandidateResult):
        if not self.csv_writer:
            return

        row = (
            [result.model]
            + [result.model_params.get(key, "") for key in self.model_param_keys]
            + [result.metrics.get(key, "") for key in self.metric_keys]
        )

        self.csv_writer.writerow(row)
        if self.csv_file:
            self.csv_file.flush()

    def close(self):
        if self.csv_file:
            self.csv_file.close()


@dataclass(slots=True)
class TuningReport:
    """Summary of all evaluated hyperparameter combinations."""

    metric: str
    maximize: bool
    results: List[CandidateResult]

    @property
    def best(self) -> CandidateResult | None:
        if not self.results:
            return None
        return self.results[0]


def _multiprocess_eval_func(
    overrides: Dict[str, object],
    config: SubmissionConfig,
    strategy: str,
    folds: int | None,
    metric: str,
    y_train: np.ndarray,
    pre_transformed_data_for_splits: List[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
) -> CandidateResult:
    # Evaluate one candidate configuration in a worker process.
    """Evaluate one candidate config in a worker process.

    The heavy pipeline transforms are precomputed per split and passed in via
    ``pre_transformed_data_for_splits`` to avoid re-fitting the feature steps for
    every hyperparameter combination. Within each split we only instantiate and
    train the model, then compute metrics on the validation slice.

    Parameters
    - overrides: dotted-key overrides applied on top of ``config``
    - strategy: 'holdout' or 'kfold' (k-fold uses stratified splits)
    - folds: number of folds when applicable, else None
    - metric: ranking metric name (e.g., 'f1') used to compute ``score``
    - y_train: full training labels (±1)
    - pre_transformed_data_for_splits: per-split tuples
        (train_idx, val_idx, X_train_transformed, X_val_transformed)
    """
    logger = get_logger(__name__)
    candidate_config = config.with_overrides(overrides)
    logger.info(
        "Evaluating pipeline '%s' with model '%s' overrides=%s strategy=%s",
        candidate_config.pipeline,
        candidate_config.model,
        overrides or "{}",
        strategy,
    )

    try:
        if strategy == "holdout":
            train_idx, val_idx, transformed_train_values, transformed_val_values = (
                pre_transformed_data_for_splits[0]
            )
            metrics = _train_on_split(
                candidate_config,
                transformed_train_values,
                transformed_val_values,
                y_train,
                train_idx,
                val_idx,
            )
        elif strategy == "kfold":
            fold_metrics: List[Dict[str, float]] = []
            for (
                train_idx,
                val_idx,
                transformed_train_values,
                transformed_val_values,
            ) in pre_transformed_data_for_splits:
                m = _train_on_split(
                    candidate_config,
                    transformed_train_values,
                    transformed_val_values,
                    y_train,
                    train_idx,
                    val_idx,
                )
                fold_metrics.append(m)
            metrics = _aggregate_fold_metrics(fold_metrics)
        else:
            raise TuningError(f"Unsupported validation strategy '{strategy}'.")

        score = float(metrics.get(metric, float("nan")))
        return CandidateResult(
            pipeline=candidate_config.pipeline,
            model=candidate_config.model,
            model_params=dict(candidate_config.model_params),
            metrics=metrics,
            score=score,
            strategy=strategy,
            folds=folds,
        )
    except Exception as e:
        logger.error("Error during evaluation of candidate %s: %s", overrides, e)
        # Return a CandidateResult with NaN scores to indicate failure
        return CandidateResult(
            pipeline=candidate_config.pipeline,
            model=candidate_config.model,
            model_params=dict(candidate_config.model_params),
            metrics={metric: float("nan")},
            score=float("nan"),
            strategy=strategy,
            folds=folds,
        )


def _prepare_splits_data(
    strategy: str,
    folds: int | None,
    config: SubmissionConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: Sequence[str],
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Prepare and cache feature matrices for all splits/folds.

    We fit the feature pipeline on the training portion of each split and apply
    it to the corresponding validation portion. The result is a list of tuples
    (train_idx, val_idx, X_train_transformed, X_val_transformed) that can be
    reused across many model hyperparameter evaluations. This is the main lever
    to keep tuning runs fast while respecting leakage constraints.
    """
    logger = get_logger(__name__)
    pre_transformed_data_for_splits: List[
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []

    split_cfg = config.split or {}
    seed = int(split_cfg.get("seed", 42))

    if strategy == "holdout":
        validation_ratio = float(split_cfg.get("validation_ratio", 0.2))
        train_idx, val_idx = _train_val_split(x_train.shape[0], validation_ratio, seed)
        transformed_train_values, transformed_val_values = _transform_split(
            config, x_train, y_train, feature_names, train_idx, val_idx
        )
        pre_transformed_data_for_splits.append(
            (train_idx, val_idx, transformed_train_values, transformed_val_values)
        )
        logger.info("Pre-transformed data for holdout split prepared.")
    elif strategy == "kfold":
        if folds is None:
            raise TuningError("Number of folds must be provided for k-fold validation.")
        rng = np.random.default_rng(seed)
        y = np.array(y_train)
        unique_classes = np.unique(y)

        class_indices = {cls: np.where(y == cls)[0] for cls in unique_classes}

        for cls in unique_classes:
            rng.shuffle(class_indices[cls])

        class_folds = {
            cls: np.array_split(class_indices[cls], folds) for cls in unique_classes
        }

        for fold_idx in range(folds):
            val_idx = np.concatenate(
                [class_folds[cls][fold_idx] for cls in unique_classes]
            )
            train_idx = np.concatenate(
                [
                    np.concatenate(
                        [class_folds[cls][i] for i in range(folds) if i != fold_idx]
                    )
                    for cls in unique_classes
                ]
            )
            rng.shuffle(train_idx)
            rng.shuffle(val_idx)
            transformed_train_values, transformed_val_values = _transform_split(
                config, x_train, y_train, feature_names, train_idx, val_idx
            )
            pre_transformed_data_for_splits.append(
                (train_idx, val_idx, transformed_train_values, transformed_val_values)
            )
        logger.info("Pre-transformed data for %d k-folds prepared (stratified).", folds)

    return pre_transformed_data_for_splits


def tune_hyperparameters(
    config: SubmissionConfig,
    candidate_overrides_list: List[Dict[str, object]],
    *,
    metric: str = "f1",
    maximize: bool = True,
    strategy: str = "holdout",
    folds: int | None = None,
    output_csv_path: Optional[Path] = None,
) -> TuningReport:
    """Evaluate a list of hyperparameter overrides using the requested strategy.

    Orchestrates the full tuning loop: prepares split-specific feature matrices,
    then evaluates each candidate in its own worker process, optionally writing
    incremental CSV rows. Returns a ``TuningReport`` with candidates sorted by
    ``score`` (according to ``metric`` and ``maximize``).

    Parameters
    - config: base submission configuration
    - candidate_overrides_list: list of dicts of dotted-key overrides
    - metric: ranking metric ('accuracy' or 'f1')
    - maximize: whether higher is better for ranking
    - strategy: 'holdout', 'kfold', or 'stratified-kfold'
    - folds: number of folds when strategy is a *kfold variant*
    - output_csv_path: optional path to append results as they arrive
    """

    logger = get_logger(__name__)

    strategy_name = strategy.lower()
    if strategy_name not in {"holdout", "kfold"}:
        raise TuningError(
            f"Unsupported validation strategy '{strategy}'. Supported strategies: holdout, kfold."
        )

    folds_value: int | None
    if strategy_name == "kfold":
        folds_value = 5 if folds is None else int(folds)
        if folds_value < 2:
            raise TuningError(
                "Number of folds must be at least 2 for k-fold validation."
            )
    else:
        folds_value = None

    x_train, _, y_train, _, _, feature_names = load_data_from_config(config)

    pre_transformed_data_for_splits = _prepare_splits_data(
        strategy_name, folds_value, config, x_train, y_train, feature_names
    )

    all_model_param_keys = set(config.model_params.keys())
    for overrides in candidate_overrides_list:
        for key in overrides:
            if key.startswith("model_params."):
                all_model_param_keys.add(key.replace("model_params.", ""))

    csv_serializer = None
    if output_csv_path:
        csv_serializer = CSVSerializer(
            model_param_keys=list(all_model_param_keys),
            metric_keys=["accuracy", "f1", "score"],
            output_path=output_csv_path,
            logger=logger,
        )

    results: List[CandidateResult] = []
    with ProcessPoolExecutor(max_workers=6) as executor:
        future_to_overrides = {
            executor.submit(
                _multiprocess_eval_func,
                overrides,
                config,
                strategy_name,
                folds_value,
                metric,
                y_train,
                pre_transformed_data_for_splits,
            ): overrides
            for overrides in candidate_overrides_list
        }
        for future in as_completed(future_to_overrides):
            overrides = future_to_overrides[future]
            try:
                result = future.result()
                results.append(result)
                if csv_serializer:
                    csv_serializer.write_result(result)
            except Exception as exc:
                logger.error("Candidate with overrides %s failed: %s", overrides, exc)

    if csv_serializer:
        csv_serializer.close()

    results.sort(
        key=lambda result: _rank_value(result.score, maximize), reverse=maximize
    )
    return TuningReport(metric=metric, maximize=maximize, results=results)


def _rank_value(value: float, maximize: bool) -> float:
    if np.isnan(value):
        return float("-inf") if maximize else float("inf")
    return value


def _transform_split(
    config: SubmissionConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: Sequence[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the feature pipeline on the training slice and apply to validation.

    This function is the single place where we call ``fit_transform`` on the
    feature pipeline, ensuring all learned statistics (imputers, encoders,
    scalers, selectors) come only from the training indices. The transformed
    matrices are returned as plain NumPy arrays to make them picklable and easy
    to ship to subprocesses.
    """
    feature_pipeline = build_pipeline(config.pipeline)

    train_frame = FeatureFrame.from_arrays(x_train[train_idx], feature_names)
    val_frame = FeatureFrame.from_arrays(x_train[val_idx], feature_names)

    y_binary = ((y_train + 1) / 2).astype(float)
    transformed_train = feature_pipeline.fit_transform(train_frame, y_binary[train_idx])
    transformed_val = feature_pipeline.transform(val_frame)

    return transformed_train.values, transformed_val.values


def _train_on_split(
    config: SubmissionConfig,
    transformed_train_values: np.ndarray,
    transformed_val_values: np.ndarray,
    y_train: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> Dict[str, float]:
    """Train the configured model on one split and compute classification metrics.

    Labels are adapted to the model via ``prepare_training_labels`` (e.g.,
    logistic models expect {0,1} while others use {-1,+1}). Predictions are
    coerced back to {-1,+1} for consistent metric computation.
    """
    logger = get_logger(__name__)
    logger.info("Training model with %d features.", transformed_train_values.shape[1])

    model_cls = resolve_model(config.model)
    model: Model = model_cls(**config.model_params)
    y_model = prepare_training_labels(model.name, y_train[train_idx])
    model.fit(transformed_train_values, y_model)

    raw_predictions = np.asarray(model.predict(transformed_val_values)).reshape(-1)
    val_predictions = np.where(raw_predictions <= 0, -1, 1).astype(int, copy=False)
    y_val = y_train[val_idx].astype(int, copy=False)

    metrics = _classification_metrics(y_val, val_predictions)
    metrics["training_samples"] = float(train_idx.size)
    metrics["validation_samples"] = float(val_idx.size)
    return metrics


def _aggregate_fold_metrics(
    metrics_list: Sequence[Dict[str, float]],
) -> Dict[str, float]:
    """Aggregate per-fold metrics by mean and population std.

    Returns a dict with keys like 'accuracy', 'f1', and their '_std' variants.
    When only one fold is available, standard deviations are reported as 0.0.
    """
    if not metrics_list:
        return {}

    aggregated: Dict[str, float] = {}
    for key in {"accuracy", "f1"}:
        values = [float(metrics[key]) for metrics in metrics_list]
        aggregated[key] = float(mean(values))
        aggregated[f"{key}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
    return aggregated


def _train_val_split(
    n_samples: int, validation_ratio: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Create a reproducible train/validation split by random permutation.

    Ensures both splits are non-empty even for tiny datasets by clipping the
    validation size to [1, n-1].
    """
    if not 0 < validation_ratio < 1:
        raise TuningError("validation_ratio must be between 0 and 1 (exclusive).")

    val_size = int(np.floor(n_samples * validation_ratio))
    val_size = min(max(val_size, 1), n_samples - 1)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    split_at = n_samples - val_size
    train_idx = indices[:split_at]
    val_idx = indices[split_at:]
    return train_idx, val_idx


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute accuracy and F1 for {-1,+1} labels.

    For stability when there are no predicted positives, precision is set to 0
    (and F1 to 0). The function also reports per-class supports for convenience.
    """
    y_true = y_true.astype(int, copy=False)
    y_pred = y_pred.astype(int, copy=False)

    accuracy = float(np.mean(y_true == y_pred))

    positive_mask = y_true == 1
    negative_mask = ~positive_mask
    predicted_positive = y_pred == 1

    tp = int(np.sum(positive_mask & predicted_positive))
    fp = int(np.sum(negative_mask & predicted_positive))
    fn = int(np.sum(positive_mask & ~predicted_positive))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    metrics: Dict[str, float] = {
        "accuracy": accuracy,
        "f1": float(f1),
        "support_positive": float(np.sum(positive_mask)),
        "support_negative": float(np.sum(negative_mask)),
    }
    return metrics
