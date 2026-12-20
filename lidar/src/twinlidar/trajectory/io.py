"""The trajectory file shared by every stage (spec Appendix A, paragraph "Trajectory file")."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar.conventions import quat_wxyz_to_rotmat, rotmat_to_quat_wxyz
from twinlidar.trajectory.spline import Spline


@dataclass(frozen=True)
class Trajectory:
    """A spline trajectory with biases, extrinsic and clock offset.

    Attributes:
        spline: pose knots of T_WB.
        bias_t_ns: bias knot times (ns), shape (L,).
        bias_gyro: gyro bias knots (rad/s, frame B), shape (L, 3).
        bias_acc: accelerometer bias knots (m/s^2, frame B), shape (L, 3).
        t_bl: extrinsic T_BL (L -> B), shape (4, 4).
        delta_lb_ns: clock offset delta_LB (ns), eq:clock-offset.
        valid: knots not in a flagged gap, shape (N,).
    """

    spline: Spline
    bias_t_ns: Int64[np.ndarray, " L"]
    bias_gyro: Float64[np.ndarray, "L 3"]
    bias_acc: Float64[np.ndarray, "L 3"]
    t_bl: Float64[np.ndarray, "4 4"]
    delta_lb_ns: int
    valid: Bool[np.ndarray, " N"]


def bias_at(
    knot_t_ns: Int64[np.ndarray, " L"],
    knots: Float64[np.ndarray, "L 3"],
    t_ns: Int64[np.ndarray, " M"],
) -> Float64[np.ndarray, "M 3"]:
    """Piecewise-linear bias at the given times (sec:imu-residuals, Biases); held at the ends."""
    x = (np.asarray(t_ns, dtype=np.int64) - int(knot_t_ns[0])).astype(np.float64)
    xk = (knot_t_ns - int(knot_t_ns[0])).astype(np.float64)
    return np.stack([np.interp(x, xk, knots[:, c]) for c in range(3)], axis=-1)


def save_trajectory(path: Path, tr: Trajectory) -> None:
    """Write the trajectory file (``.npz``) of Appendix A."""
    sp = tr.spline
    np.savez(
        path,
        t0_ns=np.int64(sp.t0_ns),
        dt_ns=np.int64(sp.dt_ns),
        q=rotmat_to_quat_wxyz(sp.r),
        p=sp.p,
        bias_t_ns=tr.bias_t_ns.astype(np.int64),
        bias_gyro=tr.bias_gyro,
        bias_acc=tr.bias_acc,
        T_BL=tr.t_bl,
        delta_LB_ns=np.int64(tr.delta_lb_ns),
        valid=tr.valid.astype(bool),
    )


def load_trajectory(path: Path) -> Trajectory:
    """Read a trajectory file written by :func:`save_trajectory`."""
    with np.load(path) as z:
        spline = Spline(
            t0_ns=int(z["t0_ns"]),
            dt_ns=int(z["dt_ns"]),
            r=quat_wxyz_to_rotmat(np.asarray(z["q"], dtype=np.float64)),
            p=np.asarray(z["p"], dtype=np.float64),
        )
        return Trajectory(
            spline=spline,
            bias_t_ns=np.asarray(z["bias_t_ns"], dtype=np.int64),
            bias_gyro=np.asarray(z["bias_gyro"], dtype=np.float64),
            bias_acc=np.asarray(z["bias_acc"], dtype=np.float64),
            t_bl=np.asarray(z["T_BL"], dtype=np.float64),
            delta_lb_ns=int(z["delta_LB_ns"]),
            valid=np.asarray(z["valid"], dtype=bool),
        )
