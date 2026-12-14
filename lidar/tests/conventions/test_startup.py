"""Start-up assertions (Appendix A, sec:environment; GTSAM flags of sec:lie)."""

from __future__ import annotations

import sys

import pytest

from twinlidar.conventions.startup import (
    EnvironmentError_,
    check_gtsam_expmap,
    check_python_environment,
)


def test_gtsam_built_with_expmap() -> None:
    check_gtsam_expmap()


def test_running_in_twin_env() -> None:
    check_python_environment()


def test_rclpy_import_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "rclpy", object())
    with pytest.raises(EnvironmentError_):
        check_python_environment()


def test_ros_sourced_shell_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A processing shell must not have ROS sourced (repository CLAUDE.md)."""
    monkeypatch.setenv("AMENT_PREFIX_PATH", "/opt/ros/humble")
    with pytest.raises(EnvironmentError_, match="AMENT_PREFIX_PATH"):
        check_python_environment()
