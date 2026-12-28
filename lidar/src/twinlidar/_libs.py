"""Handles to libraries that ship no type information.

GTSAM (compiled, no stubs), SciPy, PyArrow and ruamel.yaml's loader are typed
``Any`` here, so strict type checking stops at this boundary. Callers convert
every result to a typed value (NumPy array of known dtype, float, bool)
immediately. Imports are lazy so modules that do not need a library do not pay
for importing it.
"""

from __future__ import annotations

import importlib
import os
from typing import Any


def gtsam() -> Any:  # Any: GTSAM's Python wrapper ships no type stubs
    """The ``gtsam`` module."""
    return importlib.import_module("gtsam")


def ndimage() -> Any:  # Any: SciPy ships no type information for pyright
    """The ``scipy.ndimage`` module."""
    return importlib.import_module("scipy.ndimage")


def spatial() -> Any:  # Any: SciPy ships no type information for pyright
    """scipy.spatial (cKDTree)."""
    return importlib.import_module("scipy.spatial")


def optimize() -> Any:  # Any: SciPy ships no type information for pyright
    """The ``scipy.optimize`` module."""
    return importlib.import_module("scipy.optimize")


def sparse() -> Any:  # Any: SciPy ships no type information for pyright
    """The ``scipy.sparse`` module."""
    return importlib.import_module("scipy.sparse")


def sparse_linalg() -> Any:  # Any: SciPy ships no type information for pyright
    """The ``scipy.sparse.linalg`` module."""
    return importlib.import_module("scipy.sparse.linalg")


def linalg() -> Any:  # Any: SciPy ships no type information for pyright
    """The ``scipy.linalg`` module."""
    return importlib.import_module("scipy.linalg")


def pyarrow() -> Any:  # Any: PyArrow ships no type stubs
    """The ``pyarrow`` module."""
    return importlib.import_module("pyarrow")


def parquet() -> Any:  # Any: PyArrow ships no type stubs
    """The ``pyarrow.parquet`` module."""
    return importlib.import_module("pyarrow.parquet")


def yaml_safe() -> Any:  # Any: ruamel.yaml's load/dump are untyped
    """A ``ruamel.yaml.YAML(typ="safe")`` instance."""
    from ruamel.yaml import YAML

    return YAML(typ="safe")


def core() -> Any:  # Any: the compiled extension ships no type stubs
    """The C++ extension ``twinlidar._core`` (sec:language-split), or None if it is not built.

    Callers fall back to their NumPy reference. ``TWINLIDAR_NO_CORE=1`` forces the fallback.
    """
    if os.environ.get("TWINLIDAR_NO_CORE") == "1":
        return None
    try:
        return importlib.import_module("twinlidar._core")
    except ModuleNotFoundError:
        return None


def small_gicp() -> Any:  # Any: small_gicp's compiled module ships no type stubs
    """The ``small_gicp`` module (GICP, sec:hypotheses).

    GTSAM is loaded first, as for Open3D: small_gicp's wheel may bring its own TBB.
    """
    gtsam()
    return importlib.import_module("small_gicp")


def open3d() -> Any:  # Any: Open3D's compiled module ships no usable type stubs
    """The ``open3d`` module (ray casting, sec:synthetic).

    GTSAM is loaded first: the Open3D wheel bundles an older ``libtbb``, and once that
    is in the process GTSAM's import fails on a missing TBB symbol. With GTSAM's
    (conda) TBB loaded first, both work in one process.
    """
    gtsam()
    return importlib.import_module("open3d")
