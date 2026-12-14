"""Accelerometer calibration, spec sec:imu-calib (eq:acc-calib).

Per IMU unit, a calibration recording holds the rig still in six or more
orientations. With the mean reading a_j of each pose, the diagonal scale S_a and
bias b_a0 minimise sum_j (|S_a^-1 (a_j - b_a0)| - g)^2. Ingest then writes
calibrated readings a <- S_a^-1 (a_raw - b_a0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar import _libs
from twinlidar.ingest.static_start import static_windows


class CalibrationError(RuntimeError):
    """The calibration recording or file does not meet sec:imu-calib."""


@dataclass(frozen=True)
class AccCalibration:
    """Diagonal accelerometer calibration of one IMU unit (sec:imu-calib).

    Attributes:
        serial: the unit's serial number, as entered by the operator.
        scale: diagonal of S_a (dimensionless), shape (3,).
        bias: b_a0 (m/s^2, frame B), shape (3,).
        residual_rms_m_s2: RMS of |S_a^-1 (a_j - b_a0)| - g over the poses.
        n_poses: number of rest poses used.
        gravity_m_s2: g used in the fit.
    """

    serial: str
    scale: Float64[np.ndarray, "3"]
    bias: Float64[np.ndarray, "3"]
    residual_rms_m_s2: float
    n_poses: int
    gravity_m_s2: float

    def apply(self, acc: Float64[np.ndarray, "N 3"]) -> Float64[np.ndarray, "N 3"]:
        """Calibrated readings S_a^-1 (a_raw - b_a0) (m/s^2), shape (N, 3)."""
        return (np.asarray(acc, dtype=np.float64) - self.bias) / self.scale


def _residuals(
    params: Float64[np.ndarray, "6"], means: Float64[np.ndarray, "J 3"], g: float
) -> tuple[Float64[np.ndarray, " J"], Float64[np.ndarray, "J 6"]]:
    """Residuals |u_j| - g with u_j = (a_j - b) / s, and their Jacobian w.r.t. (s, b)."""
    s, b = params[:3], params[3:]
    u = (means - b) / s
    nu = np.linalg.norm(u, axis=1)
    r = nu - g
    du = u / nu[:, None]  # d|u| / du
    j_s = -du * u / s  # du_i/ds_i = -u_i / s_i
    j_b = -du / s  # du_i/db_i = -1 / s_i
    return r, np.hstack([j_s, j_b])


def fit_acc_calibration(
    means: Float64[np.ndarray, "J 3"],
    gravity_m_s2: float,
    *,
    serial: str = "",
    max_iterations: int = 50,
) -> AccCalibration:
    """Solve eq:acc-calib by Gauss-Newton from S_a = I, b_a0 = 0.

    Args:
        means: mean accelerometer reading of each rest pose (m/s^2, B), shape (J, 3), J >= 6.
        gravity_m_s2: g.
        serial: unit serial number to record.

    Returns:
        The calibration.

    Raises:
        CalibrationError: fewer than six poses, or poses that do not determine all
            six unknowns (rank-deficient Jacobian).
    """
    means = np.asarray(means, dtype=np.float64)
    if means.shape[0] < 6:
        raise CalibrationError(f"need at least 6 rest poses, got {means.shape[0]}")
    params = np.r_[np.ones(3), np.zeros(3)]
    for _ in range(max_iterations):
        r, jac = _residuals(params, means, gravity_m_s2)
        if np.linalg.matrix_rank(jac) < 6:
            raise CalibrationError("rest poses do not determine scale and bias on every axis")
        step, *_ = np.linalg.lstsq(jac, -r, rcond=None)
        params = params + step
        if float(np.max(np.abs(step))) < 1e-12:
            break
    r, _ = _residuals(params, means, gravity_m_s2)
    return AccCalibration(
        serial=serial,
        scale=params[:3].copy(),
        bias=params[3:].copy(),
        residual_rms_m_s2=float(np.sqrt(np.mean(r * r))),
        n_poses=int(means.shape[0]),
        gravity_m_s2=gravity_m_s2,
    )


def rest_pose_means(
    t_ns: Int64[np.ndarray, " N"],
    gyro: Float64[np.ndarray, "N 3"],
    acc: Float64[np.ndarray, "N 3"],
    *,
    window_s: float,
    n_subwindows: int,
    eps_gyro_rad_s: float,
    eps_acc_m_s2: float,
    max_norm_fraction: float,
    gravity_m_s2: float,
    min_pose_s: float,
    max_gap_s: float,
) -> Float64[np.ndarray, "J 3"]:
    """Mean raw accelerometer reading of every rest interval of at least ``min_pose_s``.

    Rest intervals are runs of windows passing eq:static-test, with the
    closeness-to-g check widened (sec:imu-calib: 20%). Windows containing an IMU
    gap longer than ``max_gap_s`` fail, so a pose never spans a gap.

    Args:
        t_ns: IMU times (ns, host clock), sorted, shape (N,).
        gyro: angular velocity (rad/s, B), shape (N, 3).
        acc: raw specific force (m/s^2, B), shape (N, 3).

    Returns:
        Pose means (m/s^2), shape (J, 3), in recording order.
    """
    w, ok = static_windows(
        t_ns,
        gyro,
        acc,
        window_s=window_s,
        n_subwindows=n_subwindows,
        eps_gyro_rad_s=eps_gyro_rad_s,
        eps_acc_m_s2=eps_acc_m_s2,
        gravity_m_s2=gravity_m_s2,
        max_norm_fraction=max_norm_fraction,
        max_gap_s=max_gap_s,
    )
    edges = np.diff(np.r_[0, ok.astype(np.int8), 0])
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)  # exclusive window index
    out: list[Float64[np.ndarray, "3"]] = []
    for s, e in zip(starts.tolist(), stops.tolist(), strict=True):
        last = e - 1 + w  # exclusive sample index
        if int(t_ns[last - 1] - t_ns[s]) >= round(min_pose_s * 1e9):
            out.append(acc[s:last].mean(axis=0))
    return np.array(out, dtype=np.float64).reshape(-1, 3)


def save_calibration(path: Path, cal: AccCalibration) -> None:
    """Write a calibration file (YAML)."""
    from twinlidar.provenance import write_yaml

    write_yaml(
        path,
        {
            "serial": cal.serial,
            "acc_scale": cal.scale.tolist(),
            "acc_bias_m_s2": cal.bias.tolist(),
            "residual_rms_m_s2": cal.residual_rms_m_s2,
            "n_poses": cal.n_poses,
            "gravity_m_s2": cal.gravity_m_s2,
        },
    )


def load_calibration(path: Path) -> AccCalibration:
    """Read a calibration file written by :func:`save_calibration`."""
    data = _libs.yaml_safe().load(path.read_text())
    try:
        cal = AccCalibration(
            serial=str(data["serial"]),
            scale=np.asarray(data["acc_scale"], dtype=np.float64).reshape(3),
            bias=np.asarray(data["acc_bias_m_s2"], dtype=np.float64).reshape(3),
            residual_rms_m_s2=float(data["residual_rms_m_s2"]),
            n_poses=int(data["n_poses"]),
            gravity_m_s2=float(data["gravity_m_s2"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"{path}: malformed calibration file ({exc})") from exc
    problems = _invalid_fields(cal)
    if problems:
        raise CalibrationError(f"{path}: invalid calibration ({'; '.join(problems)})")
    return cal


def _invalid_fields(cal: AccCalibration) -> list[str]:
    """Values that cannot come from eq:acc-calib: non-finite, non-positive, too few poses."""
    problems: list[str] = []
    if not np.all(np.isfinite(cal.scale)) or np.any(cal.scale <= 0.0):
        problems.append(f"acc_scale must be finite and positive, got {cal.scale.tolist()}")
    if not np.all(np.isfinite(cal.bias)):
        problems.append(f"acc_bias_m_s2 must be finite, got {cal.bias.tolist()}")
    if not (np.isfinite(cal.residual_rms_m_s2) and cal.residual_rms_m_s2 >= 0.0):
        problems.append(f"residual_rms_m_s2 must be finite and >= 0, got {cal.residual_rms_m_s2}")
    if cal.n_poses < 6:
        problems.append(f"n_poses must be >= 6 (six unknowns), got {cal.n_poses}")
    if not (np.isfinite(cal.gravity_m_s2) and cal.gravity_m_s2 > 0.0):
        problems.append(f"gravity_m_s2 must be finite and positive, got {cal.gravity_m_s2}")
    return problems
