from typing import Dict, Iterable, List, Tuple

import numpy as np

from mlproject.dataset.models import FeatureFrame, FeatureStep


class WinsorizeStep(FeatureStep):
    """Clips continuous columns to robust quantile bounds to limit outliers."""

    def __init__(
        self,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        roles: Iterable[str] | None = None,
    ) -> None:
        if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
            raise ValueError("Quantile bounds must satisfy 0 <= lower < upper <= 1.")
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.roles = tuple(roles or ("continuous",))
        self._bounds: Dict[str, Tuple[float, float]] = {}

    def fit(self, frame: FeatureFrame, y: np.ndarray | None = None) -> "WinsorizeStep":
        bounds: Dict[str, Tuple[float, float]] = {}
        for idx, info in enumerate(frame.infos):
            if info.role not in self.roles:
                continue
            column = frame.values[:, idx]
            if np.all(np.isnan(column)):
                continue
            lower = float(np.nanquantile(column, self.lower_quantile))
            upper = float(np.nanquantile(column, self.upper_quantile))
            if np.isnan(lower) or np.isnan(upper):
                continue
            if lower > upper:
                lower = upper
            bounds[info.name] = (lower, upper)
        self._bounds = bounds
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        if not self._bounds:
            return frame
        values = frame.values.copy()
        for idx, info in enumerate(frame.infos):
            limits = self._bounds.get(info.name)
            if limits is None:
                continue
            lower, upper = limits
            column = values[:, idx]
            mask = ~np.isnan(column)
            if not mask.any():
                continue
            column[mask] = np.clip(column[mask], lower, upper)
            values[:, idx] = column
        return FeatureFrame(values=values, names=frame.names, infos=frame.infos)
