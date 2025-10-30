from typing import Dict, List

import numpy as np

from mlproject.dataset.models import ColumnInfo, FeatureFrame, FeatureStep


class OneHotEncodingStep(FeatureStep):
    """One-hot encodes low-cardinality categorical features."""

    def __init__(
        self,
        max_cardinality: int = 10,
        min_frequency: int = 50,
        drop_original: bool = True,
    ) -> None:
        self.max_cardinality = max_cardinality
        self.min_frequency = min_frequency
        self.drop_original = drop_original
        self._encodings: Dict[str, np.ndarray] = {}

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "OneHotEncodingStep":
        for idx, info in enumerate(frame.infos):
            if info.role != "categorical":
                continue
            column = frame.values[:, idx]
            uniques, counts = np.unique(column[~np.isnan(column)], return_counts=True)
            filtered = uniques[counts >= self.min_frequency]
            if filtered.size == 0 or filtered.size > self.max_cardinality:
                continue
            self._encodings[info.name] = filtered
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        values = frame.values
        infos = list(frame.infos)
        names = list(frame.names)

        new_columns: List[np.ndarray] = []
        new_infos: List[ColumnInfo] = []
        new_names: List[str] = []
        drop_indices: List[int] = []

        for idx, info in enumerate(frame.infos):
            categories = self._encodings.get(info.name)
            if categories is None:
                continue
            column = values[:, idx]
            for category in categories:
                indicator = np.where(column == category, 1.0, 0.0)
                new_columns.append(indicator)
                new_infos.append(
                    ColumnInfo(name=f"{info.name}__{int(category)}", role="binary")
                )
                new_names.append(f"{info.name}__{int(category)}")
            if self.drop_original:
                drop_indices.append(idx)

        if not new_columns:
            return frame

        kept_mask = np.ones(values.shape[1], dtype=bool)
        kept_mask[drop_indices] = False

        kept_values = values[:, kept_mask]
        kept_infos = [info for i, info in enumerate(infos) if kept_mask[i]]
        kept_names = [name for i, name in enumerate(names) if kept_mask[i]]

        extended_values = np.column_stack([kept_values] + new_columns)
        extended_infos = kept_infos + new_infos
        extended_names = kept_names + new_names

        return FeatureFrame(
            values=extended_values, names=extended_names, infos=extended_infos
        )
