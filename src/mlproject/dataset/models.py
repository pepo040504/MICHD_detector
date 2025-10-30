"""Composable feature-pipeline utilities."""

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np


@dataclass(slots=True)
class ColumnInfo:
    """Metadata describing a single feature column."""

    name: str
    role: str  # e.g. "continuous", "categorical", "binary"
    categories: np.ndarray | None = None


@dataclass(slots=True)
class FeatureFrame:
    """Bundle of feature values with aligned column metadata."""

    values: np.ndarray
    names: List[str]
    infos: List[ColumnInfo]

    @classmethod
    def from_arrays(
        cls,
        values: np.ndarray,
        names: Sequence[str],
        infos: Sequence[ColumnInfo] | None = None,
    ) -> "FeatureFrame":
        if values.shape[1] != len(names):
            raise ValueError("Mismatch between matrix width and feature names.")
        if infos is None:
            infos = [ColumnInfo(name=str(name), role="unknown") for name in names]
        elif len(infos) != len(names):
            raise ValueError("Mismatch between feature names and column metadata.")
        return cls(
            values=values.astype(float, copy=False),
            names=list(names),
            infos=list(infos),
        )

    def copy(self) -> "FeatureFrame":
        return FeatureFrame(
            values=self.values.copy(),
            names=list(self.names),
            infos=[
                ColumnInfo(
                    name=info.name,
                    role=info.role,
                    categories=(
                        None if info.categories is None else info.categories.copy()
                    ),
                )
                for info in self.infos
            ],
        )


class FeatureStep:
    """Base class for feature-processing steps."""

    def fit(self, frame: FeatureFrame, y: np.ndarray | None = None) -> "FeatureStep":
        """Fit step-specific statistics (default: no-op)."""

        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        """Transform features using the step's fitted statistics."""

        raise NotImplementedError

    def fit_transform(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> FeatureFrame:
        """Convenience helper performing fit followed by transform."""

        self.fit(frame, y)
        return self.transform(frame)


class FeaturePipeline:
    """Composable sequence of feature steps."""

    def __init__(self, steps: Iterable[FeatureStep]) -> None:
        self.steps: List[FeatureStep] = list(steps)

    def fit_transform(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> FeatureFrame:
        """Fit each step sequentially and transform the data."""

        current = frame
        for step in self.steps:
            step.fit(current, y)
            current = step.transform(current)
        return current

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        """Apply the fitted steps sequentially."""

        current = frame
        for step in self.steps:
            current = step.transform(current)
        return current
