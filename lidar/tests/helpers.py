"""Typed readers for test assertions (artefacts are plain Parquet and YAML)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from twinlidar import _libs


def read_column(path: Path, name: str) -> np.ndarray[Any, np.dtype[Any]]:
    """One column of a Parquet file as a NumPy array."""
    return np.asarray(_libs.parquet().read_table(path).column(name).to_numpy())


def read_yaml(path: Path) -> dict[str, Any]:  # Any: YAML documents are untyped
    """A YAML mapping."""
    data: dict[str, Any] = _libs.yaml_safe().load(path.read_text())
    return data
