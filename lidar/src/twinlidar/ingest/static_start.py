"""Static-start detection, spec sec:static-start (eq:static-test).

Ingest uses it for the gyro bias of eq:body-rot and records it in meta.yaml;
the initialiser (Chapter 5) uses the full result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar.conventions import rotation_between


@dataclass(frozen=True)
class StaticStart:
    """Result of sec:static-start.

    Attributes:
        found: a static interval of the required length was detected; if False,
            the fallback interval was used and a warning is due.
        t_start_ns: first IMU time of the interval (ns).
        t_end_ns: last IMU time of the interval (ns).
        gyro_bias: b_g = mean angular velocity over the interval (rad/s, B), shape (3,).
        acc_bias: b_a = a_mean - g a_mean/|a_mean|, the excess along gravity (m/s^2, B).
        mean_acc: mean specific force over the interval (m/s^2, B), shape (3,).
        r0: R_WB at the first knot: smallest rotation taking mean_acc to +z (zero yaw).
    """

    found: bool
    t_start_ns: int
    t_end_ns: int
    gyro_bias: Float64[np.ndarray, "3"]
    acc_bias: Float64[np.ndarray, "3"]
    mean_acc: Float64[np.ndarray, "3"]
    r0: Float64[np.ndarray, "3 3"]


def _window_spread(
    x: Float64[np.ndarray, "N 3"], w: int
) -> tuple[Float64[np.ndarray, " M"], Float64[np.ndarray, "M 3"]]:
    """RMS of |x_j - mean| and the mean over every window of ``w`` consecutive samples.

    Uses cumulative sums: rms^2 = mean(|x|^2) - |mean(x)|^2. Returns arrays of
    length N - w + 1 (window i covers samples i .. i + w - 1).
    """
    c1 = np.vstack([np.zeros((1, 3)), np.cumsum(x, axis=0)])
    c2 = np.r_[0.0, np.cumsum(np.sum(x * x, axis=1))]
    mean = (c1[w:] - c1[:-w]) / w
    msq = (c2[w:] - c2[:-w]) / w
    var = np.maximum(msq - np.sum(mean * mean, axis=1), 0.0)
    return np.sqrt(var), mean


def static_windows(
    t_ns: Int64[np.ndarray, " N"],
    gyro: Float64[np.ndarray, "N 3"],
    acc: Float64[np.ndarray, "N 3"],
    *,
    window_s: float,
    eps_gyro_rad_s: float,
    eps_acc_m_s2: float,
    gravity_m_s2: float,
    max_norm_fraction: float,
) -> tuple[int, Bool[np.ndarray, " M"]]:
    """Which sliding windows pass eq:static-test.

    Args:
        t_ns: IMU times (ns), sorted, shape (N,).
        gyro: angular velocity (rad/s, B), shape (N, 3).
        acc: specific force (m/s^2, B), shape (N, 3).
        window_s: window length (s).
        eps_gyro_rad_s: epsilon_omega, bound on the RMS gyro spread.
        eps_acc_m_s2: epsilon_a, bound on the RMS accelerometer spread.
        gravity_m_s2: g.
        max_norm_fraction: bound on ||mean a| - g| / g (0.05 in the spec).

    Returns:
        The window length in samples, and a pass flag per window start.
    """
    n = int(t_ns.shape[0])
    if n < 2:
        return 1, np.zeros(0, dtype=np.bool_)
    dt = float(np.median(np.diff(t_ns))) * 1e-9
    w = max(2, round(window_s / dt))
    if n < w:
        return w, np.zeros(0, dtype=np.bool_)
    sg, _ = _window_spread(gyro, w)
    sa, ma = _window_spread(acc, w)
    norm_ok = np.abs(np.linalg.norm(ma, axis=1) - gravity_m_s2) < max_norm_fraction * gravity_m_s2
    return w, (sg < eps_gyro_rad_s) & (sa < eps_acc_m_s2) & norm_ok


def detect_static_start(
    t_ns: Int64[np.ndarray, " N"],
    gyro: Float64[np.ndarray, "N 3"],
    acc: Float64[np.ndarray, "N 3"],
    *,
    window_s: float,
    eps_gyro_rad_s: float,
    eps_acc_m_s2: float,
    max_norm_fraction: float,
    fallback_duration_s: float,
    gravity_m_s2: float,
) -> StaticStart:
    """First static interval of at least ``window_s`` (sec:static-start, eq:static-test).

    The interval runs from the first passing window to the end of the last
    consecutive passing window. Without one, the first ``fallback_duration_s`` is
    treated as quasi-static and ``found`` is False.

    Args:
        t_ns: IMU times (ns, host clock after the clock map), sorted, shape (N,).
        gyro: angular velocity (rad/s, frame B), shape (N, 3).
        acc: specific force (m/s^2, frame B), calibrated if a calibration exists, shape (N, 3).

    Returns:
        The static-start record.
    """
    w, ok = static_windows(
        t_ns,
        gyro,
        acc,
        window_s=window_s,
        eps_gyro_rad_s=eps_gyro_rad_s,
        eps_acc_m_s2=eps_acc_m_s2,
        gravity_m_s2=gravity_m_s2,
        max_norm_fraction=max_norm_fraction,
    )
    passing = np.flatnonzero(ok)
    found = passing.shape[0] > 0
    if found:
        first = int(passing[0])
        # Extend over the run of consecutive passing windows.
        breaks = np.flatnonzero(np.diff(passing) != 1)
        last = int(passing[breaks[0]]) if breaks.shape[0] else int(passing[-1])
        s, e = first, last + w
    else:
        e = int(
            np.searchsorted(t_ns, int(t_ns[0]) + round(fallback_duration_s * 1e9), side="right")
        )
        s, e = 0, max(e, 1)
    bg = gyro[s:e].mean(axis=0)
    ma = acc[s:e].mean(axis=0)
    norm = float(np.linalg.norm(ma))
    ba = ma - gravity_m_s2 * ma / norm
    r0 = rotation_between(ma, np.array([0.0, 0.0, 1.0]))
    return StaticStart(found, int(t_ns[s]), int(t_ns[e - 1]), bg, ba, ma, r0)
