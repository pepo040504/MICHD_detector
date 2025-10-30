"""Data loading and submission utilities shared across the project."""

import csv
import os
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np

from mlproject.config import SubmissionConfig


class DataLoadingError(RuntimeError):
    """Raised when data loading fails."""


def load_data_from_config(
    config: SubmissionConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load all data based on the submission configuration."""
    data_cfg = config.data or {}
    data_root = data_cfg.get("root", "data")
    sub_sample = data_cfg.get("sub_sample", False)

    x_train, x_test, y_train, train_ids, test_ids = load_csv_data(
        data_root, sub_sample=sub_sample
    )
    feature_names = load_feature_names(data_root)

    if x_train.shape[0] != y_train.shape[0]:
        raise DataLoadingError(
            f"Mismatch between training features ({x_train.shape[0]}) and labels ({y_train.shape[0]})."
        )
    if x_train.shape[1] != len(feature_names):
        raise DataLoadingError(
            f"Mismatch between training data columns ({x_train.shape[1]}) and feature names ({len(feature_names)})."
        )

    return (
        x_train,
        x_test,
        y_train.astype(int, copy=False),
        train_ids,
        test_ids,
        feature_names,
    )


def load_csv_data(data_path: str | os.PathLike[str], sub_sample: bool = False):
    """Load the Kaggle/AIcrowd formatted dataset into numpy arrays."""

    data_path = Path(data_path)
    y_train = _load_or_cache_array(
        data_path / "y_train.csv", dtype=int, usecols=1
    ).astype(int, copy=False)
    x_train = _load_or_cache_array(data_path / "x_train.csv")
    x_test = _load_or_cache_array(data_path / "x_test.csv")

    train_ids = x_train[:, 0].astype(dtype=int)
    test_ids = x_test[:, 0].astype(dtype=int)
    x_train = x_train[:, 1:]
    x_test = x_test[:, 1:]

    if sub_sample:
        y_train = y_train[::50]
        x_train = x_train[::50]
        train_ids = train_ids[::50]

    return x_train, x_test, y_train, train_ids, test_ids


def create_csv_submission(ids: Iterable[int], y_pred: Iterable[int], name: str) -> None:
    """Create a CSV file in the expected submission format."""

    if not all(int(label) in (-1, 1) for label in y_pred):
        raise ValueError("y_pred can only contain values -1, 1")

    with open(name, "w", newline="") as csvfile:
        fieldnames = ["Id", "Prediction"]
        writer = csv.DictWriter(csvfile, delimiter=",", fieldnames=fieldnames)
        writer.writeheader()
        for record_id, prediction in zip(ids, y_pred):
            writer.writerow({"Id": int(record_id), "Prediction": int(prediction)})


def load_feature_names(data_path: str | os.PathLike[str]) -> list[str]:
    """Return the feature names (excluding the Id column) from x_train.csv."""

    data_path = Path(data_path)
    with open(data_path / "x_train.csv") as handle:
        header = handle.readline().strip().split(",")
    return header[1:]


def _load_or_cache_array(
    csv_path: Path,
    *,
    dtype: type | None = None,
    usecols: int | tuple[int, ...] | None = None,
) -> np.ndarray:
    """Load a CSV as a NumPy array, caching the parsed result as .npy."""

    npy_path = csv_path.with_suffix(".npy")
    if npy_path.exists():
        return np.load(npy_path)

    array = np.genfromtxt(
        csv_path,
        delimiter=",",
        skip_header=1,
        dtype=dtype if dtype is not None else float,
        usecols=usecols,
    )
    np.save(npy_path, array)
    return array
