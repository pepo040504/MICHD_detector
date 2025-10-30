"""Feature pipeline definitions and lookup helpers."""

from typing import Callable, Dict, Iterable, Tuple
from mlproject.dataset.models import FeaturePipeline

from mlproject.dataset.steps import (
    BaseCleanerStep,
    ImputeStep,
    MissingIndicatorStep,
    OneHotEncodingStep,
    RoleInferenceStep,
    RiskFeatureStep,
    SVMFeatureSelectionStep,
    StandardizeStep,
    VarianceThresholdStep,
    WinsorizeStep,
    LogisticFeatureSelectionStep,
)


def _logistic_baseline() -> FeaturePipeline:
    return FeaturePipeline(
        [
            BaseCleanerStep(drop_missing_threshold=0.12),
            RoleInferenceStep(),
            ImputeStep(),
            StandardizeStep(),
            OneHotEncodingStep(max_cardinality=6, min_frequency=50, drop_original=True),
        ]
    )


def _logistic_onehot() -> FeaturePipeline:
    return FeaturePipeline(
        [
            BaseCleanerStep(),
            RoleInferenceStep(),
            MissingIndicatorStep(threshold=0.05),
            ImputeStep(),
            StandardizeStep(),
            OneHotEncodingStep(
                max_cardinality=12, min_frequency=30, drop_original=True
            ),
        ]
    )


def _logistic_risk() -> FeaturePipeline:
    return FeaturePipeline(
        [
            BaseCleanerStep(),
            RoleInferenceStep(),
            MissingIndicatorStep(threshold=0.05),
            ImputeStep(),
            RiskFeatureStep(),
            StandardizeStep(),
            OneHotEncodingStep(
                max_cardinality=10, min_frequency=25, drop_original=True
            ),
        ]
    )


def _svm_drop() -> FeaturePipeline:
    svm_params = {
        "batch_size": 256,
        "lambda_": 1e-4,
        "gamma_0": 0.015,
        "beta1": 0.87,
        "beta2": 0.999,
        "max_epochs": 40,
    }
    return FeaturePipeline(
        [
            BaseCleanerStep(),
            RoleInferenceStep(),
            ImputeStep(),
            StandardizeStep(),
            OneHotEncodingStep(
                max_cardinality=10, min_frequency=50, drop_original=True
            ),
            SVMFeatureSelectionStep(threshold=0.01, svm_params=svm_params),
        ]
    )


def _svm_robust() -> FeaturePipeline:
    svm_params = {
        "batch_size": 256,
        "lambda_": 1e-4,
        "gamma_0": 0.015,
        "beta1": 0.87,
        "beta2": 0.999,
        "max_epochs": 60,
    }
    return FeaturePipeline(
        [
            BaseCleanerStep(drop_columns={"Id"}, drop_missing_threshold=0.90),
            RoleInferenceStep(categorical_max_unique=25),
            MissingIndicatorStep(threshold=0.05),
            ImputeStep(),
            RiskFeatureStep(),
            WinsorizeStep(lower_quantile=0.01, upper_quantile=0.99),
            StandardizeStep(),
            OneHotEncodingStep(
                max_cardinality=15, min_frequency=100, drop_original=True
            ),
            VarianceThresholdStep(threshold=1e-4),
            SVMFeatureSelectionStep(relative_threshold=0.1, svm_params=svm_params),
        ]
    )


def _logistic_oneshot() -> FeaturePipeline:
    logistic_params = {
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

    return FeaturePipeline(
        [
            BaseCleanerStep(drop_columns={"Id"}, drop_missing_threshold=0.12),
            RoleInferenceStep(categorical_max_unique=25),
            MissingIndicatorStep(threshold=0),
            ImputeStep(),
            RiskFeatureStep(),
            WinsorizeStep(lower_quantile=0.01, upper_quantile=0.99),
            StandardizeStep(),
            OneHotEncodingStep(),
            VarianceThresholdStep(threshold=1e-4),
            LogisticFeatureSelectionStep(
                relative_threshold=0.1, logistic_params=logistic_params
            ),
        ]
    )


def _logistic_robust() -> FeaturePipeline:
    logistic_params = {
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

    return FeaturePipeline(
        [
            BaseCleanerStep(
                drop_columns={"Id"},
                drop_missing_threshold=0.9,
                max_unique_to_keep=150,
            ),
            RoleInferenceStep(categorical_max_unique=30),
            RiskFeatureStep(),
            WinsorizeStep(lower_quantile=0.01, upper_quantile=0.99),
            MissingIndicatorStep(threshold=0.1),
            ImputeStep(),
            StandardizeStep(),
            OneHotEncodingStep(max_cardinality=20),
            VarianceThresholdStep(threshold=1e-6),
            LogisticFeatureSelectionStep(
                relative_threshold=0.01, logistic_params=logistic_params
            ),
        ]
    )


_FACTORIES: Dict[str, Callable[[], FeaturePipeline]] = {
    "logistic_baseline": _logistic_baseline,
    "baseline": _logistic_baseline,
    "logistic_onehot": _logistic_onehot,
    "logistic_risk": _logistic_risk,
    "svm_drop": _svm_drop,
    "svm_robust": _svm_robust,
    "logistic_oneshot": _logistic_oneshot,
    "logistic_robust": _logistic_robust,
}


def build_pipeline(name: str) -> FeaturePipeline:
    try:
        factory = _FACTORIES[name]
    except KeyError as exc:
        available = ", ".join(sorted(_FACTORIES))
        raise ValueError(f"Unknown pipeline '{name}'. Available: {available}") from exc
    return factory()


def list_pipelines() -> Iterable[Tuple[str, Callable[[], FeaturePipeline]]]:
    return _FACTORIES.items()


__all__ = ["build_pipeline", "list_pipelines"]
