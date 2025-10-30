"""Model abstractions for training and inference."""

from abc import ABC, abstractmethod
from typing import Any


class Model(ABC):
    """Simple estimator protocol used across pipelines."""

    name: str = "base"

    def __init__(self, **hyperparams: Any) -> None:
        self.hyperparams = hyperparams

    @abstractmethod
    def fit(self, x_train, y_train) -> None:
        """Fit the model parameters."""

    @abstractmethod
    def predict(self, x) -> Any:
        """Generate predictions for the given design matrix."""

    @abstractmethod
    def predict_scores(self, x) -> Any:
        """
        Returns continuous scores for ROC/AUC comparison.
        For logistic regression: probability of positive class.
        For SVM: decision function (margin).
        """
