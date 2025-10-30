"""Shared helpers and small utilities for feature steps."""

from typing import Tuple
import numpy as np
from mlproject.dataset.constants import (
    SINGLE_DIGIT_SENTINELS,
    DOUBLE_DIGIT_SENTINELS,
    TRIPLE_DIGIT_SENTINELS,
    QUAD_DIGIT_SENTINELS,
    FIVE_DIGIT_SENTINELS,
    SIX_DIGIT_SENTINELS,
    SPECIAL_SENTINELS,
    ZERO_SENTINELS,
)


def compute_unique(values: np.ndarray) -> np.ndarray:
    mask = ~np.isnan(values)
    if not mask.any():
        return np.array([], dtype=float)
    return np.unique(values[mask])


def apply_sentinels(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Map codebook sentinel families to NaN (missing) and zeros where appropriate.

    Returns the transformed array and a boolean mask indicating locations that became missing.
    """

    zero_mask = np.isin(values, list(ZERO_SENTINELS))
    values = values.copy()
    values[zero_mask] = 0.0

    missing_mask = np.isin(
        values,
        list(
            SINGLE_DIGIT_SENTINELS
            | DOUBLE_DIGIT_SENTINELS
            | TRIPLE_DIGIT_SENTINELS
            | QUAD_DIGIT_SENTINELS
            | FIVE_DIGIT_SENTINELS
            | SIX_DIGIT_SENTINELS
            | SPECIAL_SENTINELS
        ),
    )
    values[missing_mask] = np.nan
    return values, missing_mask


def looks_binary(values: np.ndarray) -> bool:
    if values.size == 0:
        return False
    allowed = {0.0, 1.0, 2.0}
    return set(values).issubset(allowed)


def map_binary(values: np.ndarray) -> np.ndarray:
    mapped = np.full_like(values, np.nan, dtype=float)
    mapped[values == 1.0] = 1.0
    mapped[values == 2.0] = 0.0
    mapped[values == 0.0] = 0.0
    return mapped


def mode(values: np.ndarray) -> float:
    mask = ~np.isnan(values)
    if not mask.any():
        return 0.0
    uniques, counts = np.unique(values[mask], return_counts=True)
    return float(uniques[np.argmax(counts)])


def safe_mean(values: np.ndarray) -> float:
    mask = ~np.isnan(values)
    if not mask.any():
        return 0.0
    return float(np.mean(values[mask]))


def safe_std(values: np.ndarray) -> float:
    mask = ~np.isnan(values)
    if not mask.any():
        return 1.0
    std = float(np.std(values[mask]))
    return std if std > 0 else 1.0


def is_integer_like(values: np.ndarray) -> bool:
    if values.size == 0:
        return True
    return np.allclose(values, np.round(values), equal_nan=True)
