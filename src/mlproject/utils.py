"""Logging helpers with sensible defaults for scripts."""

import logging
from typing import Optional
import numpy as np

_DEFAULT_FORMAT = "[%(levelname)s] %(message)s"


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a module-level logger with a default stream handler."""

    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def validate_inputs(
    y: np.ndarray,
    tx: np.ndarray = None,
    w: np.ndarray = None,
    gamma: float = None,
    lambda_: float = None,
):
    """
    Validate common input dimensions for ML functions.

    Args:
        y: numpy array of shape=(N, )
        tx: numpy array of shape=(N, D)
        w: numpy array of shape=(D, ) - optional
        gamma: float value - optional
        lambda_: float value - optional

    Raises:
        ValueError: if dimensions are incompatible
    """

    if y.ndim != 1:
        raise ValueError(f"y must be 1-dimensional, got {y.ndim} dimensions")

    if tx is not None:
        if tx.ndim != 2:
            raise ValueError(f"tx must be 2-dimensional, got {tx.ndim} dimensions")

        if y.shape[0] != tx.shape[0]:
            raise ValueError(
                f"y length {y.shape[0]} must be equal to tx rows {tx.shape[0]}"
            )

    if w is not None:
        if not isinstance(w, np.ndarray):
            raise ValueError(f"w must be a numpy array, got {type(w)}")
        if w.ndim != 1:
            raise ValueError(f"w must be 1-dimensional, got {w.ndim} dimensions")
        if w.shape[0] != tx.shape[1]:
            raise ValueError(
                f"w length {w.shape[0]} must be equal to tx columns {tx.shape[1]}"
            )

    if gamma is not None:
        if not isinstance(gamma, (int, float)):
            raise ValueError(f"gamma must be a number, got {type(gamma)}")
        if gamma <= 0:
            raise ValueError(f"gamma must be positive")

    if lambda_ is not None:
        if not isinstance(lambda_, (int, float)):
            raise ValueError(f"lambda must be a number, got {type(lambda_)}")
        if lambda_ < 0:
            raise ValueError(f"lambda must be not negative")
