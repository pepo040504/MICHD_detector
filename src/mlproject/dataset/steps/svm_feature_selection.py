from typing import List

import numpy as np

from mlproject.dataset.models import FeatureFrame, FeatureStep
from mlproject.models.svm import AdamSVMModel
from mlproject.utils import get_logger


class SVMFeatureSelectionStep(FeatureStep):
    """Select features based on SVM weights magnitude using the AdamSVMModel."""

    def __init__(
        self,
        threshold: float = 1e-4,
        relative_threshold: float | None = None,
        svm_params: dict | None = None,
    ) -> None:
        self.threshold = threshold
        self.relative_threshold = relative_threshold
        svm_params = svm_params or {
            "batch_size": 256,
            "lambda_": 1e-4,
            "gamma_0": 0.015,
            "beta1": 0.87,
            "beta2": 0.999,
            "max_epochs": 40,
        }
        self._svm_model = AdamSVMModel(**svm_params)
        self._selected_indices: List[int] = []
        self._selected_features: List[str] = []
        self.logger = get_logger(self.__class__.__name__)

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "SVMFeatureSelectionStep":
        if y is None:
            raise ValueError("Target values (y) are required for SVM feature selection")

        X = frame.values.copy()
        self.logger.info(
            "SVMFeatureSelectionStep: Starting with %d features.", len(frame.names)
        )

        self._svm_model.fit(X, y)
        importance = np.abs(self._svm_model.w)

        actual = self.threshold
        if self.relative_threshold is not None:
            if not (0.0 <= self.relative_threshold <= 1.0):
                raise ValueError("relative_threshold must be between 0.0 and 1.0.")
            actual = float(
                self.relative_threshold
                * (np.max(importance) if importance.size else 0.0)
            )

        selected = importance > actual
        if not np.any(selected):
            if importance.size:
                self.logger.warning(
                    "SVMFeatureSelectionStep: no features above threshold %.2e. Keeping the top feature.",
                    actual,
                )
                selected = importance == np.max(importance)
            else:
                self._selected_indices = []
                self._selected_features = []
                return self

        self._selected_indices = np.where(selected)[0].tolist()
        self._selected_features = [frame.names[i] for i in self._selected_indices]
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        if not self._selected_indices:
            raise RuntimeError(
                "SVMFeatureSelectionStep must be fitted before transform()."
            )
        values = frame.values[:, self._selected_indices]
        names = [frame.names[i] for i in self._selected_indices]
        infos = [frame.infos[i] for i in self._selected_indices]
        return FeatureFrame(values=values, names=names, infos=infos)
