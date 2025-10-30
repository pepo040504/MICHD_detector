"""Utility helpers shared across model training workflows."""

import numpy as np


def prepare_training_labels(model_name: str, y_train: np.ndarray) -> np.ndarray:
    """Convert labels into the representation expected by the model."""

    if "logistic" in model_name:
        return ((y_train + 1) / 2).astype(np.float64)
    return y_train.astype(np.float64)


__all__ = ["prepare_training_labels"]
