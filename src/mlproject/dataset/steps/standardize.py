from typing import Dict, Tuple

import numpy as np

from mlproject.dataset.models import FeatureFrame, FeatureStep
from ._utils import safe_mean, safe_std


class StandardizeStep(FeatureStep):
    """Standardizes continuous columns to zero mean and unit variance."""

    def __init__(self) -> None:
        self._stats: Dict[str, Tuple[float, float]] = {}

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "StandardizeStep":
        for idx, info in enumerate(frame.infos):
            if info.role != "continuous":
                continue
            column = frame.values[:, idx]
            mean = safe_mean(column)
            std = safe_std(column)
            self._stats[info.name] = (mean, std)
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        values = frame.values.copy()
        for idx, info in enumerate(frame.infos):
            if info.role != "continuous":
                continue
            mean, std = self._stats.get(info.name, (0.0, 1.0))
            values[:, idx] = (values[:, idx] - mean) / std
        return FeatureFrame(values=values, names=frame.names, infos=frame.infos)
