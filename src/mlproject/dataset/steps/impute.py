from typing import Dict, List

import numpy as np

from mlproject.dataset.models import ColumnInfo, FeatureFrame, FeatureStep
from ._utils import mode


class ImputeStep(FeatureStep):
    """Fills missing values using per-column strategies."""

    def __init__(self) -> None:
        self._impute_values: Dict[str, float] = {}

    def fit(self, frame: FeatureFrame, y: np.ndarray | None = None) -> "ImputeStep":
        values = frame.values
        for idx, info in enumerate(frame.infos):
            column = values[:, idx]
            if info.role == "continuous":
                impute_value = float(np.nanmedian(column))
            elif info.role == "categorical":
                impute_value = mode(column)
            else:  # binary or unknown
                impute_value = 0.0 if np.isnan(column).any() else float(column[0])
            self._impute_values[info.name] = impute_value
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        values = frame.values.copy()
        for idx, info in enumerate(frame.infos):
            impute_value = self._impute_values.get(info.name, 0.0)
            column = values[:, idx]
            mask = np.isnan(column)
            if mask.any():
                column[mask] = impute_value
            values[:, idx] = column
        return FeatureFrame(values=values, names=frame.names, infos=frame.infos)
