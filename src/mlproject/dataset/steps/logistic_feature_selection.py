from typing import List

import numpy as np

from mlproject.dataset.models import FeatureFrame, FeatureStep
from mlproject.models import WeightedRegularizedLogisticRegressionModel
from mlproject.utils import get_logger


class LogisticFeatureSelectionStep(FeatureStep):
    """Selects features based on logistic regression weights magnitude."""

    def __init__(
        self,
        threshold: float = 1e-4,
        relative_threshold: float | None = None,
        logistic_params: dict | None = None,
    ) -> None:
        self.threshold = threshold
        self.relative_threshold = relative_threshold
        self.logistic_params = logistic_params or {
            "optimizer": "adam",
            "max_iters": 100,
            "optimal_threshold": 0.7,
            "lambda_": 1e-8,
            "tol": 1e-6,
            "patience": 100,
            "clip_norm": 0,
            "eps": 1e-8,
            "beta1": 0.95,
            "beta2": 0.9995,
            "gamma": 0.01,
        }
        self._selected_features: List[str] = []
        self._selected_indices: List[int] = []
        self._logistic_model = WeightedRegularizedLogisticRegressionModel()
        self.logger = get_logger(__name__)

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "LogisticFeatureSelectionStep":
        if y is None:
            raise ValueError(
                "Target values (y) are required for logistic feature selection"
            )

        X = frame.values.copy()

        # Train WeightedRegularizedLogisticRegressionModel
        self._logistic_model.hyperparams = self.logistic_params
        self._logistic_model.fit(X, y)

        # Select features based on weight magnitude
        importance_scores = np.abs(self._logistic_model.w)

        actual_threshold = self.threshold
        if self.relative_threshold is not None:
            if not (0.0 <= self.relative_threshold <= 1.0):
                raise ValueError("relative_threshold must be between 0.0 and 1.0.")
            if importance_scores.size > 0:
                actual_threshold = self.relative_threshold * np.max(importance_scores)
            else:
                actual_threshold = 0.0

        selected_mask = importance_scores > actual_threshold

        if not np.any(selected_mask):
            if importance_scores.size > 0:
                self.logger.warning(
                    "No features selected with threshold %f. Selecting the top feature.",
                    actual_threshold,
                )
                selected_mask = importance_scores == np.max(importance_scores)
            else:
                self._selected_indices = []
                self._selected_features = []
                return self

        self._selected_indices = np.where(selected_mask)[0].tolist()
        self._selected_features = [frame.names[i] for i in self._selected_indices]

        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        if not self._selected_features:
            raise RuntimeError(
                "LogisticFeatureSelectionStep must be fitted before transform()."
            )

        selected_values = frame.values[:, self._selected_indices]
        selected_names = [frame.names[i] for i in self._selected_indices]
        selected_infos = [frame.infos[i] for i in self._selected_indices]

        return FeatureFrame(
            values=selected_values,
            names=selected_names,
            infos=selected_infos,
        )
