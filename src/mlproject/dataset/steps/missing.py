from typing import List
import numpy as np
from mlproject.dataset.models import ColumnInfo, FeatureFrame, FeatureStep
from mlproject.utils import get_logger


class MissingIndicatorStep(FeatureStep):
    """Appends missing-value indicators for columns above a threshold."""

    def __init__(
        self, threshold: float = 0.1, correlation_threshold: float = 0
    ) -> None:
        self.threshold = threshold
        self.correlation_threshold = correlation_threshold
        self._indicator_indices: List[int] = []
        self._indicator_names: List[str] = []
        self.logger = get_logger(self.__class__.__name__)

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "MissingIndicatorStep":
        if self.correlation_threshold is not None and y is None:
            raise ValueError(
                "Target values (y) are required for correlation-based missing indicator selection."
            )

        indicator_indices: List[int] = []
        indicator_names: List[str] = []

        for idx, info in enumerate(frame.infos):
            # Missing rate
            column = frame.values[:, idx]
            missing_mask = np.isnan(column)
            missing_rate = float(missing_mask.mean())

            if missing_rate < self.threshold:
                continue

            # Correlation between missingness and the target variable
            missing_indicator_for_corr = missing_mask.astype(float)

            # Only consider data points where both missing_indicator and y are valid
            valid_indices = ~np.isnan(missing_indicator_for_corr) & ~np.isnan(y)

            if np.sum(valid_indices) > 1:  # Need at least 2 points for correlation
                correlation_value = np.corrcoef(
                    missing_indicator_for_corr[valid_indices], y[valid_indices]
                )[0, 1]
                if np.isnan(
                    correlation_value
                ):  # Handle cases where one variable has no variance
                    correlation_value = 0.0
            else:
                correlation_value = 0.0  # Not enough data to calculate correlation

            if abs(correlation_value) < self.correlation_threshold:
                continue

            indicator_indices.append(idx)
            indicator_names.append(f"{info.name}__missing")
            log_msg = "MissingIndicatorStep: Adding missing indicator for '%s' (missing rate %.2f%% >= threshold %.2f%%, correlation %.4f >= threshold %.4f)"
            self.logger.info(
                log_msg,
                info.name,
                missing_rate * 100,
                self.threshold * 100,
                abs(correlation_value),
                self.correlation_threshold,
            )

        self._indicator_indices = indicator_indices
        self._indicator_names = indicator_names
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        if not self._indicator_indices:
            return frame

        indicators = [
            np.isnan(frame.values[:, idx]).astype(float)
            for idx in self._indicator_indices
        ]
        extended_values = np.column_stack([frame.values] + indicators)
        extended_infos = frame.infos + [
            ColumnInfo(name=name, role="binary") for name in self._indicator_names
        ]
        extended_names = frame.names + list(self._indicator_names)
        self.logger.info(
            "MissingIndicatorStep: Added %d missing indicator features.",
            len(self._indicator_names),
        )
        return FeatureFrame(
            values=extended_values,
            names=extended_names,
            infos=extended_infos,
        )
