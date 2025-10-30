"""Submission entrypoint expected by the grading infrastructure.

This module is executable directly (``python run.py``). To make imports work
without installing the package, we add the local ``src/`` folder to
``sys.path`` automatically when present.
"""

import sys
from pathlib import Path


# Ensure local 'src' is importable when running without uv/pip install
_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if _SRC.exists():
    sys.path.insert(0, str(_SRC))

from mlproject.config import ConfigError, load_best_config
from mlproject.workflows.runner import execute_submission


def main() -> None:
    """Execute the default configuration without relying on Typer."""

    try:
        config = load_best_config()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)
    try:
        result = execute_submission(config)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
    except NotImplementedError as exc:
        message = str(exc) or "Required functionality is not yet implemented."
        print(message, file=sys.stderr)
        sys.exit(1)

    message = f"Executed pipeline '{result.pipeline}' with model '{result.model}'."
    if result.output_path:
        message += f" Submission saved to {result.output_path}."
    print(message)


if __name__ == "__main__":
    main()
