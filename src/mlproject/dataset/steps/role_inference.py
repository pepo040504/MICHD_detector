from typing import Iterable, List
import numpy as np
from mlproject.dataset.constants import LIKELY_BINARY_FEATURES
from mlproject.dataset.models import ColumnInfo, FeatureFrame, FeatureStep
from ._utils import compute_unique, is_integer_like, looks_binary


class RoleInferenceStep(FeatureStep):
    """Infers feature roles (binary/categorical/continuous) from the cleaned matrix."""

    def __init__(
        self,
        categorical_max_unique: int = 20,
        binary_overrides: Iterable[str] | None = None,
        categorical_overrides: Iterable[str] | None = None,
        continuous_overrides: Iterable[str] | None = None,
    ) -> None:
        self.categorical_max_unique = categorical_max_unique
        self.binary_overrides = set(binary_overrides or ()) | LIKELY_BINARY_FEATURES
        self.categorical_overrides = set(categorical_overrides or ())
        self.continuous_overrides = set(continuous_overrides or ())
        self._inferred_infos: List[ColumnInfo] = []

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "RoleInferenceStep":
        inferred_infos: List[ColumnInfo] = []

        for idx, info in enumerate(frame.infos):
            name = info.name
            column = frame.values[:, idx]
            role, categories = self._infer_role(name, column)
            inferred_infos.append(
                ColumnInfo(name=name, role=role, categories=categories)
            )

        self._inferred_infos = inferred_infos
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        if not self._inferred_infos:
            raise RuntimeError("RoleInferenceStep must be fitted before transform().")
        return FeatureFrame(
            values=frame.values, names=frame.names, infos=list(self._inferred_infos)
        )

    def _infer_role(
        self, name: str, column: np.ndarray
    ) -> tuple[str, np.ndarray | None]:
        if name in self.continuous_overrides:
            return "continuous", None
        if name in self.categorical_overrides:
            categories = compute_unique(column)
            return "categorical", categories
        if name in self.binary_overrides:
            return "binary", None

        unique_values = compute_unique(column)
        if unique_values.size == 0:
            return "continuous", None

        non_nan = unique_values[~np.isnan(unique_values)]

        if name in self.binary_overrides or looks_binary(non_nan):
            return "binary", None

        if non_nan.size <= self.categorical_max_unique and is_integer_like(non_nan):
            categories = np.sort(non_nan)
            return "categorical", categories

        return "continuous", None
