"""Configuration utilities for selecting pipelines and models."""

import json
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "best.json"


class ConfigError(RuntimeError):
    """Raised when a configuration file is missing or malformed."""


@dataclass(slots=True)
class SubmissionConfig:
    """Typed representation of the submission configuration."""

    pipeline: str
    model: str
    model_params: Dict[str, Any]
    data: Dict[str, Any]
    split: Dict[str, Any]
    submission: Dict[str, Any]
    tuning: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SubmissionConfig":
        try:
            return cls(
                pipeline=str(payload.get("pipeline", "baseline")),
                model=str(payload.get("model", "")),
                model_params=dict(payload.get("model_params", {})),
                data=dict(payload.get("data", {})),
                split=dict(payload.get("split", {})),
                submission=dict(payload.get("submission", {})),
                tuning=dict(payload.get("tuning", {})),
            )
        except Exception as exc:  # pragma: no cover - defensive
            raise ConfigError("Unable to parse configuration payload") from exc

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pipeline": self.pipeline,
            "model": self.model,
            "model_params": dict(self.model_params),
            "data": dict(self.data),
            "split": dict(self.split),
            "submission": dict(self.submission),
            "tuning": dict(self.tuning),
        }

    def with_overrides(self, overrides: Mapping[str, Any]) -> "SubmissionConfig":
        data = self.to_dict()
        apply_overrides(data, overrides.items())
        return SubmissionConfig.from_dict(data)


def load_best_config(path: Path | None = None) -> SubmissionConfig:
    """Load the canonical submission configuration."""

    path = path or DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:  # pragma: no cover
        raise ConfigError(f"Invalid JSON in configuration file: {path}") from exc
    return SubmissionConfig.from_dict(payload)


def parse_assignments(assignments: Iterable[str]) -> Dict[str, Any]:
    """Parse CLI style key=value strings into a flat dictionary."""

    overrides: Dict[str, Any] = {}
    for assignment in assignments:
        if "=" not in assignment:
            raise ConfigError(
                f"Invalid override '{assignment}'. Expected the form key=value."
            )
        key, value = assignment.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ConfigError(f"Invalid override '{assignment}'. Key cannot be empty.")
        overrides[key] = _coerce_value(value)
    return overrides


def apply_overrides(
    config: MutableMapping[str, Any], overrides: Iterable[tuple[str, Any]]
) -> None:
    """Apply dotted-key overrides to a nested dictionary in-place."""

    for key, value in overrides:
        path = key.split(".")
        cursor: MutableMapping[str, Any] = config
        for segment in path[:-1]:
            if segment not in cursor or not isinstance(cursor[segment], MutableMapping):
                cursor[segment] = {}
            cursor = cursor[segment]
        cursor[path[-1]] = value


def _coerce_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        pass
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw
