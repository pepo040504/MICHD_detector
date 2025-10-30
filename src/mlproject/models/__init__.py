"""Model registry exposed to pipelines."""

from typing import Dict, Type

from mlproject.models.base import Model
from mlproject.models.logistic import (
    WeightedRegularizedLogisticRegressionModel,
)
from mlproject.models.svm import AdamSVMModel

MODEL_REGISTRY: Dict[str, Type[Model]] = {
    WeightedRegularizedLogisticRegressionModel.name: WeightedRegularizedLogisticRegressionModel,
    AdamSVMModel.name: AdamSVMModel,
}


def resolve_model(name: str) -> Type[Model]:
    try:
        return MODEL_REGISTRY[name]
    except KeyError as exc:  # pragma: no cover - defensive
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{name}'. Available: {known}") from exc


__all__ = ["Model", "resolve_model", "MODEL_REGISTRY"]
