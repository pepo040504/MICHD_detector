from typing import List

import numpy as np

from mlproject.dataset.models import ColumnInfo, FeatureFrame, FeatureStep
from mlproject.utils import get_logger


class VarianceThresholdStep(FeatureStep):
    """Drops columns whose variance falls below a fixed threshold."""

    def __init__(self, threshold: float = 1e-4) -> None:
        if threshold < 0:
            raise ValueError("Variance threshold must be non-negative.")
        self.threshold = threshold
        self._selected_indices: List[int] = []
        self._selected_infos: List[ColumnInfo] = []
        self.logger = get_logger(self.__class__.__name__)

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "VarianceThresholdStep":
        selected_indices: List[int] = []
        selected_infos: List[ColumnInfo] = []
        variances: List[float] = []
        for idx, info in enumerate(frame.infos):
            column = frame.values[:, idx]
            variance = float(np.nanvar(column))
            variances.append(variance)
            if variance <= self.threshold:
                self.logger.info(
                    "Dropping feature '%s' due to low variance (%.2e <= %.2e).",
                    info.name,
                    variance,
                    self.threshold,
                )
                continue
            selected_indices.append(idx)
            selected_infos.append(info)
        if not selected_indices and frame.values.shape[1] > 0:
            var_array = np.asarray(variances, dtype=float)
            if np.isnan(var_array).all():
                best_idx = 0
                best_variance = 0.0
            else:
                best_idx = int(np.nanargmax(var_array))
                best_variance = float(var_array[best_idx])
            best_info = frame.infos[best_idx]
            self.logger.warning(
                "All features fell below variance threshold %.2e. Retaining '%s' with variance %.2e to avoid empty design matrix.",
                self.threshold,
                best_info.name,
                best_variance,
            )
            selected_indices = [best_idx]
            selected_infos = [best_info]
        self._selected_indices = selected_indices
        self._selected_infos = selected_infos
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        if not self._selected_indices:
            return FeatureFrame(
                values=np.empty((frame.values.shape[0], 0)),
                names=[],
                infos=[],
            )
        selected_values = frame.values[:, self._selected_indices]
        selected_names = [frame.names[i] for i in self._selected_indices]
        selected_infos = [
            ColumnInfo(
                name=info.name,
                role=info.role,
                categories=(
                    None if info.categories is None else info.categories.copy()
                ),
            )
            for info in self._selected_infos
        ]
        return FeatureFrame(
            values=selected_values, names=selected_names, infos=selected_infos
        )
