from typing import Dict, Optional

import numpy as np

from mlproject.dataset.models import ColumnInfo, FeatureFrame, FeatureStep


class TargetEncodingStep(FeatureStep):
    """Replace categories with smoothed per-category target means (binary tasks)."""

    def __init__(self, smoothing: float = 10.0) -> None:
        self.smoothing = smoothing
        self._encodings: Dict[str, Dict[float, float]] = {}
        self._global_mean: Optional[float] = None

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "TargetEncodingStep":
        if y is None:
            raise ValueError("TargetEncodingStep requires y during fit().")
        self._encodings = {}
        self._global_mean = float(np.nanmean(y))
        for idx, info in enumerate(frame.infos):
            if info.role != "categorical":
                continue
            column = frame.values[:, idx]
            encodings: Dict[float, float] = {}
            cats = np.unique(column[~np.isnan(column)])
            for cat in cats:
                mask = column == cat
                cat_mean = float(np.nanmean(y[mask]))
                n_cat = int(np.sum(mask))
                smooth = (n_cat * cat_mean + self.smoothing * self._global_mean) / (
                    n_cat + self.smoothing
                )
                encodings[float(cat)] = float(smooth)
            self._encodings[info.name] = encodings
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        values = frame.values.copy()
        infos = list(frame.infos)
        for idx, info in enumerate(infos):
            if info.role != "categorical":
                continue
            encodings = self._encodings.get(info.name)
            if encodings is None:
                continue
            col = values[:, idx]
            new_col = np.full_like(col, self._global_mean, dtype=float)
            for cat, val in encodings.items():
                new_col[col == float(cat)] = val
            values[:, idx] = new_col
            infos[idx] = ColumnInfo(name=info.name, role="numerical")
        return FeatureFrame(values=values, names=frame.names, infos=infos)
