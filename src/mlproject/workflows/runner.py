"""High-level orchestration utilities for running pipelines."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from mlproject.io import create_csv_submission, load_data_from_config
from mlproject.config import SubmissionConfig
from mlproject.models import Model, resolve_model
from mlproject.models.utils import prepare_training_labels
from mlproject.dataset.models import FeatureFrame
from mlproject.utils import get_logger
from mlproject.dataset.pipelines import build_pipeline


@dataclass(slots=True)
class RunnerResult:
    pipeline: str
    model: str
    output_path: Optional[Path]
    metrics: Dict[str, float]


def execute_submission(
    config: SubmissionConfig, *, dry_run: bool = False
) -> RunnerResult:
    """Execute the selected pipeline and train the requested model."""

    logger = get_logger(__name__)
    feature_pipeline = build_pipeline(config.pipeline)
    model_cls = resolve_model(config.model)
    model: Model = model_cls(**config.model_params)

    logger.info("Running pipeline '%s' with model '%s'", config.pipeline, model.name)

    x_train, x_test, y_train, _, test_ids, feature_names = load_data_from_config(config)

    train_frame = FeatureFrame.from_arrays(x_train, feature_names)
    test_frame = FeatureFrame.from_arrays(x_test, feature_names)

    y_for_steps = ((y_train + 1) / 2).astype(float)
    transformed_train = feature_pipeline.fit_transform(train_frame, y_for_steps)
    transformed_test = feature_pipeline.transform(test_frame)

    train_matrix = transformed_train.values
    test_matrix = transformed_test.values
    y_model = prepare_training_labels(model.name, y_train)
    model.fit(train_matrix, y_model)

    predictions = np.asarray(model.predict(test_matrix)).reshape(-1)

    output_path = None
    if not dry_run:
        output_path = _resolve_output_path(config)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        create_csv_submission(test_ids, predictions, output_path.as_posix())

    return RunnerResult(
        pipeline=config.pipeline,
        model=model.name,
        output_path=output_path,
        metrics={},
    )


def _resolve_output_path(config: SubmissionConfig) -> Path:
    target = (config.submission or {}).get("output_path", "outputs/submission.csv")
    path = Path(target)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path
