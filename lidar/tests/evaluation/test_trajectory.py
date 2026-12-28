"""Trajectory metrics (sec:eval-gt)."""

from __future__ import annotations

import numpy as np
import pytest

from twinlidar.conventions import so3_exp
from twinlidar.evaluation.trajectory import rotation_split
from twinlidar.trajectory.spline import Spline


def _truth(n: int = 60) -> Spline:
    s = np.arange(n) * 0.05
    r = so3_exp(np.stack([0.3 * np.sin(s), 0.2 * np.cos(2 * s), 0.8 * s], axis=1))
    p = np.stack([np.cos(s), np.sin(s), 0.1 * s], axis=1)
    return Spline(0, 50_000_000, r, p)


def _times(sp: Spline) -> np.ndarray:
    return np.arange(sp.t_start_ns, sp.t_end_ns, 10_000_000, dtype=np.int64)


def test_constant_rotation_is_tilt_and_leaves_no_shape_error() -> None:
    """A constant world rotation gives its tilt, whatever yaw comes with it."""
    truth = _truth()
    tilt = np.radians([0.06, -0.08, 0.0])
    for yaw in (0.0, 0.7):
        c = so3_exp(tilt[None])[0] @ so3_exp(np.array([[0.0, 0.0, yaw]]))[0]
        est = Spline(truth.t0_ns, truth.dt_ns, c @ truth.r, truth.p @ c.T)
        split = rotation_split(est, truth, _times(truth))
        assert split.tilt_deg == pytest.approx(0.1, abs=1e-6)
        assert split.shape_rms_deg == pytest.approx(0.0, abs=1e-6)


def test_varying_rotation_is_shape_error() -> None:
    """A rotation error that averages out over the walk is shape error, not tilt."""
    truth = _truth(200)
    s = np.arange(200)
    e = np.radians(0.1) * np.stack([np.sin(s * np.pi / 10), np.cos(s * np.pi / 10), 0 * s], axis=1)
    est = Spline(truth.t0_ns, truth.dt_ns, so3_exp(e) @ truth.r, truth.p)
    split = rotation_split(est, truth, _times(truth))
    assert split.shape_rms_deg == pytest.approx(0.1, rel=0.05)
    assert split.tilt_deg < 0.005
