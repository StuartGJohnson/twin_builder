"""Start-up assertions of spec Appendix A (sec:environment, Rules) and sec:lie."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from twinlidar import _libs
from twinlidar.conventions.lie import se3_exp

EXPECTED_ENV_NAME: str = "twin"


class EnvironmentError_(RuntimeError):
    """The process is not running in the environment the spec requires."""


def check_python_environment(expected: str = EXPECTED_ENV_NAME) -> None:
    """Assert Python comes from the conda env ``expected`` and ROS is not loaded.

    Raises:
        EnvironmentError_: wrong interpreter, ``rclpy`` already imported, or a
            ROS-sourced shell (``AMENT_PREFIX_PATH`` set).
    """
    prefix = Path(sys.prefix)
    if prefix.name != expected:
        raise EnvironmentError_(
            f"Python must come from the conda env '{expected}', not {prefix} "
            "(run `conda activate twin`)."
        )
    if "rclpy" in sys.modules:
        raise EnvironmentError_(
            "rclpy is imported: ROS and the processing code never share a process."
        )
    if os.environ.get("AMENT_PREFIX_PATH"):
        # Processing shells never source ROS (repository CLAUDE.md).
        raise EnvironmentError_(
            "AMENT_PREFIX_PATH is set: this shell has ROS sourced. Use a shell that "
            "only runs `conda activate twin`."
        )


def check_gtsam_expmap(seed: int = 0) -> None:
    """Assert GTSAM retracts Pose3 and Rot3 with the exponential map (sec:lie).

    Checks numerically that ``T.retract(xi) == T * Expmap(xi)`` for a random pose
    and tangent, and that ``Pose3.Expmap`` agrees with :func:`se3_exp` (tangent
    ordered rotation first).

    Raises:
        EnvironmentError_: GTSAM was built without POSE3_EXPMAP / ROT3_EXPMAP, or
            its tangent ordering differs from the spec's.
    """
    gtsam = _libs.gtsam()
    rng = np.random.default_rng(seed)
    xi = rng.normal(scale=0.7, size=6)
    xi0 = rng.normal(scale=0.7, size=6)
    t0 = gtsam.Pose3.Expmap(xi0)
    retracted = np.asarray(t0.retract(xi).matrix())
    composed = np.asarray(t0.compose(gtsam.Pose3.Expmap(xi)).matrix())
    if not np.allclose(retracted, composed, atol=1e-12):
        raise EnvironmentError_("gtsam Pose3.retract is not the exponential map (POSE3_EXPMAP).")
    r0 = gtsam.Rot3.Expmap(xi0[:3])
    r_retr = np.asarray(r0.retract(xi[:3]).matrix())
    r_comp = np.asarray(r0.compose(gtsam.Rot3.Expmap(xi[:3])).matrix())
    if not np.allclose(r_retr, r_comp, atol=1e-12):
        raise EnvironmentError_("gtsam Rot3.retract is not the exponential map (ROT3_EXPMAP).")
    if not np.allclose(np.asarray(gtsam.Pose3.Expmap(xi).matrix()), se3_exp(xi), atol=1e-12):
        raise EnvironmentError_("gtsam Pose3.Expmap disagrees with twinlidar se3_exp.")


def check_cuda() -> None:
    """Assert a CUDA device is visible to PyTorch (SDF refinement needs it, ch:sdf-refinement)."""
    import torch

    if not torch.cuda.is_available():
        raise EnvironmentError_("CUDA is not visible to PyTorch; SDF refinement needs a GPU.")


def run_startup_checks(*, need_cuda: bool = False) -> None:
    """Run every start-up assertion of sec:environment."""
    check_python_environment()
    check_gtsam_expmap()
    if need_cuda:
        check_cuda()
