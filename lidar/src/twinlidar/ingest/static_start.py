"""Static-start detection, spec sec:static-start.

Ingest uses it for the gyro bias of eq:body-rot; the initialiser (Chapter 5)
uses the full result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar.conventions import rotation_between


@dataclass(frozen=True)
class StaticStart:
    """Result of sec:static-start.

    Attributes:
        found: a stationary interval of the required length was detected; if
            False, the fallback interval was used and a warning is due.
        t_start_ns: first IMU time of the interval (ns).
        t_end_ns: last IMU time of the interval (ns).
        gyro_bias: b_g = mean angular velocity over the interval (rad/s, B), shape (3,).
        mean_acc: mean specific force over the interval (m/s^2, B), shape (3,).
        r0: R_WB at the first knot: smallest rotation taking mean_acc to +z (zero yaw).
    """

    found: bool
    t_start_ns: int
    t_end_ns: int
    gyro_bias: Float64[np.ndarray, "3"]
    mean_acc: Float64[np.ndarray, "3"]
    r0: Float64[np.ndarray, "3 3"]


def detect_static_start(
    t_ns: Int64[np.ndarray, " N"],
    gyro: Float64[np.ndarray, "N 3"],
    acc: Float64[np.ndarray, "N 3"],
    *,
    min_duration_s: float,
    max_gyro_norm_rad_s: float,
    max_acc_deviation_m_s2: float,
    fallback_duration_s: float,
    gravity_m_s2: float,
) -> StaticStart:
    """Find the first stationary interval of at least ``min_duration_s`` (sec:static-start).

    A sample is stationary when |omega| < ``max_gyro_norm_rad_s`` and
    ||a| - g| < ``max_acc_deviation_m_s2``. The thresholds apply to individual
    samples, as the spec states them. Without such an interval, the first
    ``fallback_duration_s`` is treated as quasi-static and ``found`` is False.

    Args:
        t_ns: IMU times (ns, host clock after the clock map), sorted, shape (N,).
        gyro: angular velocity (rad/s, frame B), shape (N, 3).
        acc: specific force (m/s^2, frame B), shape (N, 3).

    Returns:
        The static-start record.
    """
    ok = (np.linalg.norm(gyro, axis=1) < max_gyro_norm_rad_s) & (
        np.abs(np.linalg.norm(acc, axis=1) - gravity_m_s2) < max_acc_deviation_m_s2
    )
    # Runs of consecutive stationary samples.
    edges = np.diff(np.r_[0, ok.astype(np.int8), 0])
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)  # exclusive
    min_ns = round(min_duration_s * 1e9)
    sel: tuple[int, int] | None = None
    for s, e in zip(starts.tolist(), stops.tolist(), strict=True):
        if int(t_ns[e - 1] - t_ns[s]) >= min_ns:
            sel = (s, e)
            break
    found = sel is not None
    if sel is None:
        e = int(
            np.searchsorted(t_ns, int(t_ns[0]) + round(fallback_duration_s * 1e9), side="right")
        )
        sel = (0, max(e, 1))
    s, e = sel
    bg = gyro[s:e].mean(axis=0)
    ma = acc[s:e].mean(axis=0)
    r0 = rotation_between(ma, np.array([0.0, 0.0, 1.0]))
    return StaticStart(found, int(t_ns[s]), int(t_ns[e - 1]), bg, ma, r0)
