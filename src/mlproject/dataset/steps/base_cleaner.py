from typing import Iterable, List
import numpy as np
from mlproject.dataset.constants import DROP_METADATA_COLUMNS, LIKELY_BINARY_FEATURES
from mlproject.dataset.models import ColumnInfo, FeatureFrame, FeatureStep
from mlproject.utils import get_logger
from ._utils import apply_sentinels, compute_unique, looks_binary, map_binary


class BaseCleanerStep(FeatureStep):
    """Drops metadata columns, decodes sentinels, and normalises binaries."""

    def __init__(
        self,
        drop_columns: Iterable[str] | None = None,
        binary_overrides: Iterable[str] | None = None,
        max_unique_to_keep: int | None = None,
        drop_missing_threshold: float | None = None,
    ) -> None:
        self.drop_columns = set(drop_columns or ()) | DROP_METADATA_COLUMNS
        self.binary_overrides = set(binary_overrides or ()) | LIKELY_BINARY_FEATURES
        self.max_unique_to_keep = max_unique_to_keep
        self.drop_missing_threshold = drop_missing_threshold
        self.logger = get_logger(self.__class__.__name__)
        self._feature_names: List[str] = []
        self._binary_names: set[str] = set()
        self._column_infos: List[ColumnInfo] = []

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "BaseCleanerStep":
        values = frame.values
        keep_columns: List[np.ndarray] = []
        keep_names: List[str] = []
        infos: List[ColumnInfo] = []

        for idx, name in enumerate(frame.names):
            if name in self.drop_columns:
                continue

            column = values[:, idx].astype(float, copy=True)
            column, _ = apply_sentinels(column)
            unique_values = compute_unique(column)
            missing_rate = float(np.isnan(column).mean())

            if (
                self.drop_missing_threshold is not None
                and missing_rate > self.drop_missing_threshold
            ):
                self.logger.info(
                    "Dropping feature '%s' due to missing rate %.2f%%.",
                    name,
                    missing_rate * 100,
                )
                continue
            unique_count = unique_values.size

            if unique_count == 0:
                continue

            if (
                self.max_unique_to_keep is not None
                and unique_count > self.max_unique_to_keep
            ):
                self.logger.info(
                    "Dropping feature '%s' due to high cardinality (%d unique).",
                    name,
                    unique_count,
                )
                continue

            if name in self.binary_overrides or looks_binary(unique_values):
                column = map_binary(column)
                self._binary_names.add(name)

            keep_columns.append(column)
            keep_names.append(name)
            infos.append(ColumnInfo(name=name, role="unknown"))

        self._column_infos = infos
        self._feature_names = keep_names
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        if not self._column_infos:
            raise RuntimeError("BaseCleanerStep must be fitted before transform().")

        values = frame.values
        selected_columns: List[np.ndarray] = []
        for info in self._column_infos:
            idx = frame.names.index(info.name)
            column = values[:, idx].astype(float, copy=True)
            column, _ = apply_sentinels(column)

            if info.name in self._binary_names:
                column = map_binary(column)

            selected_columns.append(column)

        cleaned = (
            np.column_stack(selected_columns)
            if selected_columns
            else np.empty((frame.values.shape[0], 0))
        )
        return FeatureFrame(
            values=cleaned,
            names=list(self._feature_names),
            infos=[
                ColumnInfo(name=info.name, role="unknown")
                for info in self._column_infos
            ],
        )
