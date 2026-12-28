"""Trajectory metrics with ground truth (sec:eval-gt)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar.conventions import so3_exp, so3_log
from twinlidar.trajectory.spline import Spline, evaluate


def trajectory_error(
    estimate: Spline, truth: Spline, t_ns: Int64[np.ndarray, " T"]
) -> tuple[Float64[np.ndarray, " T"], Float64[np.ndarray, " T"], Spline]:
    """Position (m) and rotation (deg) error after the best yaw and shift of the truth.

    Yaw and position are the gauge (eq:gauge-prior); roll and pitch are not aligned because
    gravity makes them observable. Also returns the truth moved into the estimate's frame.
    """
    a, b = evaluate(estimate, t_ns), evaluate(truth, t_ns)
    # Yaw maximising sum tr(R_a^T Rz(yaw) R_b).
    m = np.einsum("nij,nkj->ik", a.r, b.r)
    yaw = float(np.arctan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1]))
    rz = so3_exp(np.array([[0.0, 0.0, yaw]]))[0]
    shift = (a.p - b.p @ rz.T).mean(axis=0)
    pos = np.linalg.norm(a.p - b.p @ rz.T - shift, axis=1)
    rot = np.degrees(np.linalg.norm(so3_log(np.swapaxes(a.r, 1, 2) @ (rz @ b.r)), axis=1))
    moved = Spline(truth.t0_ns, truth.dt_ns, rz @ truth.r, truth.p @ rz.T + shift)
    return pos, rot, moved


@dataclass(frozen=True)
class RotationSplit:
    """Rotation error split into a constant and the rest (sec:eval-gt, Trajectory).

    Attributes:
        tilt_deg: map tilt, the roll and pitch angle of the best-fit constant rotation: the
            angle it turns the vertical by (deg).
        shape_rms_deg: shape rotation error, the RMS left after removing that rotation (deg).
    """

    tilt_deg: float
    shape_rms_deg: float


def rotation_split(estimate: Spline, truth: Spline, t_ns: Int64[np.ndarray, " T"]) -> RotationSplit:
    """Map tilt and shape rotation error of ``estimate`` at the times ``t_ns``.

    The constant rotation C acts in W: it maximises sum tr(R_est^T C R_true). Its yaw is the
    gauge's, so the result does not depend on an earlier yaw alignment.
    """
    a, b = evaluate(estimate, t_ns), evaluate(truth, t_ns)
    u, _, vt = np.linalg.svd(np.einsum("nij,nkj->ik", a.r, b.r))
    c = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    rest = so3_log(np.swapaxes(a.r, 1, 2) @ (c @ b.r))
    return RotationSplit(
        tilt_deg=float(np.degrees(np.arctan2(np.hypot(c[0, 2], c[1, 2]), c[2, 2]))),
        shape_rms_deg=float(np.degrees(np.sqrt(np.einsum("ni,ni->", rest, rest) / t_ns.shape[0]))),
    )
