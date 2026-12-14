"""Quaternion round trips ROS <-> internal/GTSAM <-> PyPose (sec:quaternions)."""

from __future__ import annotations

import numpy as np
import pytest

from twinlidar import _libs
from twinlidar.conventions import (
    gtsam_to_wxyz,
    normalize_wxyz,
    pypose_to_wxyz,
    quat_wxyz_to_rotmat,
    ros_to_wxyz,
    rotmat_to_quat_wxyz,
    so3_exp,
    wxyz_to_gtsam,
    wxyz_to_pypose,
    wxyz_to_ros,
)


def _random_quats(seed: int, n: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return normalize_wxyz(rng.normal(size=(n, 4)))


def test_rotmat_quaternion_roundtrip_including_pi() -> None:
    q = _random_quats(0)
    np.testing.assert_allclose(rotmat_to_quat_wxyz(quat_wxyz_to_rotmat(q)), q, atol=1e-12)
    # Rotations by exactly pi about each axis and a generic axis (w = 0).
    axes = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [1.0, 1.0, 1.0]])
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    r = so3_exp(axes * np.pi)
    np.testing.assert_allclose(quat_wxyz_to_rotmat(rotmat_to_quat_wxyz(r)), r, atol=1e-12)


def test_known_quaternion_order() -> None:
    """90 deg about +z is (w, x, y, z) = (cos 45, 0, 0, sin 45); ROS fields (0, 0, s, c)."""
    c = np.cos(np.pi / 4)
    q = np.array([c, 0.0, 0.0, c])
    np.testing.assert_allclose(
        quat_wxyz_to_rotmat(q), so3_exp(np.array([0, 0, np.pi / 2])), atol=1e-15
    )
    np.testing.assert_allclose(wxyz_to_ros(q), [0.0, 0.0, c, c])
    np.testing.assert_allclose(wxyz_to_pypose(q), [0.0, 0.0, c, c])


def test_ros_gtsam_pypose_roundtrip() -> None:
    for q in _random_quats(1, 10):
        ros = wxyz_to_ros(q)
        g = wxyz_to_gtsam(ros_to_wxyz(ros))
        np.testing.assert_allclose(np.asarray(g.matrix()), quat_wxyz_to_rotmat(q), atol=1e-12)
        back = pypose_to_wxyz(wxyz_to_pypose(gtsam_to_wxyz(g)))
        np.testing.assert_allclose(back, q, atol=1e-12)
        w, x, y, z = q
        g_direct = _libs.gtsam().Rot3.Quaternion(w, x, y, z)
        np.testing.assert_allclose(
            np.asarray(g_direct.matrix()), np.asarray(g.matrix()), atol=1e-12
        )


def test_pypose_library_order() -> None:
    """If PyPose is installed (optional, Appendix A), check its storage order."""
    pp = pytest.importorskip("pypose")
    import torch

    q = _random_quats(2, 5)
    so3 = pp.SO3(torch.tensor(wxyz_to_pypose(q)))
    np.testing.assert_allclose(so3.matrix().numpy(), quat_wxyz_to_rotmat(q), atol=1e-6)


def test_rotmat_to_quat_equal_diagonal() -> None:
    """120 deg about (1,1,1): trace and diagonal all zero; the w branch is right (PR #1 review)."""
    r = so3_exp(np.ones(3) / np.sqrt(3.0) * np.radians(120.0))
    np.testing.assert_allclose(rotmat_to_quat_wxyz(r), [0.5, 0.5, 0.5, 0.5], atol=1e-12)
