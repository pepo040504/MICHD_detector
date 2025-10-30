from typing import Dict, List, Tuple

import numpy as np

from mlproject.dataset.models import ColumnInfo, FeatureFrame, FeatureStep
from ._utils import safe_mean, safe_std


class RiskFeatureStep(FeatureStep):
    """Adds engineered risk features inspired by the BRFSS codebook."""

    def __init__(self) -> None:
        self._scalers: Dict[str, Tuple[float, float]] = {}

    def fit(
        self, frame: FeatureFrame, y: np.ndarray | None = None
    ) -> "RiskFeatureStep":
        risk_matrix, risk_infos = self._compute_raw_risk_features(frame)
        for idx, info in enumerate(risk_infos):
            column = risk_matrix[:, idx]
            mean = safe_mean(column)
            std = safe_std(column)
            self._scalers[info.name] = (mean, std)
        return self

    def transform(self, frame: FeatureFrame) -> FeatureFrame:
        risk_matrix, risk_infos = self._compute_raw_risk_features(frame)
        scaled_columns: List[np.ndarray] = []
        scaled_infos: List[ColumnInfo] = []

        for idx, info in enumerate(risk_infos):
            mean, std = self._scalers.get(info.name, (0.0, 1.0))
            scaled = (risk_matrix[:, idx] - mean) / std
            scaled_columns.append(scaled)
            scaled_infos.append(info)

        if not scaled_columns:
            return frame

        extended_values = np.column_stack([frame.values] + scaled_columns)
        extended_infos = frame.infos + scaled_infos
        extended_names = frame.names + [info.name for info in scaled_infos]

        return FeatureFrame(
            values=extended_values, names=extended_names, infos=extended_infos
        )

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #
    def _compute_raw_risk_features(
        self, frame: FeatureFrame
    ) -> Tuple[np.ndarray, List[ColumnInfo]]:
        index = {name: idx for idx, name in enumerate(frame.names)}

        def col(name: str, default: float = 0.0) -> np.ndarray:
            if name not in index:
                return np.full(frame.values.shape[0], default, dtype=float)
            return frame.values[:, index[name]]

        def indicator(column: np.ndarray, predicate) -> np.ndarray:
            return predicate(column).astype(float)

        chronic_conditions = [
            indicator(col("CVDSTRK3"), lambda v: v == 1),
            indicator(col("CHCKIDNY"), lambda v: v == 1),
            indicator(col("DIABETE3"), lambda v: np.isin(v, (1, 2, 4))),
            indicator(col("HAVARTH3"), lambda v: v == 1),
            indicator(col("ADDEPEV2"), lambda v: v == 1),
            indicator(col("CHCCOPD1"), lambda v: v == 1),
        ]
        chronic_count = np.clip(np.sum(chronic_conditions, axis=0), 0, None)

        cardio_factors = [
            indicator(col("BPHIGH4"), lambda v: np.isin(v, (1, 2))),
            indicator(col("BPMEDS"), lambda v: v == 1),
            indicator(col("TOLDHI2"), lambda v: v == 1),
        ]
        cardio_score = np.sum(cardio_factors, axis=0)

        functional_limits = np.sum(
            [
                indicator(col("DIFFWALK"), lambda v: v == 1),
                indicator(col("DIFFDRES"), lambda v: v == 1),
                indicator(col("DIFFALON"), lambda v: v == 1),
                indicator(col("QLACTLM2"), lambda v: v == 1),
            ],
            axis=0,
        )

        lifestyle_flags = [
            indicator(col("SMOKE100"), lambda v: v == 1),
            indicator(col("EXERANY2"), lambda v: v == 2),
            indicator(col("DRNKANY5"), lambda v: v == 1),
            indicator(col("DRNK3GE5"), lambda v: v > 0),
            indicator(col("FRUIT1"), lambda v: v == 0),
            indicator(col("VEGETAB1"), lambda v: v == 0),
        ]
        lifestyle_score = np.sum(lifestyle_flags, axis=0)

        activity_minutes = col("PA1MIN_") + col("PAMIN11_") + col("PAMIN21_")

        bmi = col("_BMI5") / 100.0
        obesity = indicator(bmi, lambda v: v >= 30.0)

        age_group = col("_AGEG5YR")
        age65plus = indicator(age_group, lambda v: v >= 13)

        risk_features = [
            ("risk_chronic_count", chronic_count),
            ("risk_cardio_score", cardio_score),
            ("risk_functional_limits", functional_limits),
            ("risk_lifestyle_score", lifestyle_score),
            ("risk_activity_hours", activity_minutes / 60.0),
            ("risk_bmi", bmi),
            ("risk_obesity", obesity),
            ("risk_age65plus", age65plus),
        ]

        matrix = np.column_stack([values for _, values in risk_features])
        infos = [ColumnInfo(name=name, role="continuous") for name, _ in risk_features]
        return matrix, infos
