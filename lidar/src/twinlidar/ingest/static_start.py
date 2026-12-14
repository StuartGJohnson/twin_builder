"""Static-start detection, spec sec:static-start (eq:static-test).

Ingest uses it for the gyro bias of eq:body-rot and records it in meta.yaml;
the initialiser (Chapter 5) uses the full result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar.conventions import rotation_between


class StaticStartError(ValueError):
    """The start interval gives no usable gravity direction (zero or non-finite mean)."""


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


def subwindow_spread(
    x: Float64[np.ndarray, "N 3"], m: int, n_sub: int
) -> tuple[Float64[np.ndarray, " M"], Float64[np.ndarray, "M 3"]]:
    """Statistic of eq:static-test for every sliding window of ``n_sub * m`` samples.

    The window starting at sample i is split into ``n_sub`` sub-windows of ``m``
    samples with means x_s; returns rms_s |x_s - x_mean| and the window mean x_mean.
    Arrays have length N - n_sub * m + 1.
    """
    c1 = np.vstack([np.zeros((1, 3)), np.cumsum(x, axis=0)])
    sub = (c1[m:] - c1[:-m]) / m  # mean of samples i .. i + m - 1
    n_win = x.shape[0] - n_sub * m + 1
    subs = np.stack([sub[j * m : j * m + n_win] for j in range(n_sub)], axis=0)  # (S, M, 3)
    mean = subs.mean(axis=0)
    rms = np.sqrt(np.mean(np.sum((subs - mean) ** 2, axis=2), axis=0))
    return rms, mean


def static_windows(
    t_ns: Int64[np.ndarray, " N"],
    gyro: Float64[np.ndarray, "N 3"],
    acc: Float64[np.ndarray, "N 3"],
    *,
    window_s: float,
    n_subwindows: int,
    eps_gyro_rad_s: float,
    eps_acc_m_s2: float,
    gravity_m_s2: float,
    max_norm_fraction: float,
    max_gap_s: float,
) -> tuple[int, Bool[np.ndarray, " M"]]:
    """Which sliding windows pass eq:static-test (spread of sub-window means).

    Args:
        t_ns: IMU times (ns), sorted, shape (N,).
        gyro: angular velocity (rad/s, B), shape (N, 3).
        acc: specific force (m/s^2, B), shape (N, 3).
        window_s: window length (s).
        n_subwindows: sub-windows per window (5 in the spec).
        eps_gyro_rad_s: epsilon_omega, bound on the RMS gyro spread.
        eps_acc_m_s2: epsilon_a, bound on the RMS accelerometer spread.
        gravity_m_s2: g.
        max_norm_fraction: bound on ||mean a| - g| / g (0.05 in the spec).
        max_gap_s: a window containing a step between IMU samples longer than this
            fails: its samples do not cover window_s of continuous rest.

    Returns:
        The window length in samples, and a pass flag per window start.
    """
    n = int(t_ns.shape[0])
    if n < 2:
        return 1, np.zeros(0, dtype=np.bool_)
    dt = float(np.median(np.diff(t_ns))) * 1e-9
    m = max(1, round(window_s / n_subwindows / dt))
    w = m * n_subwindows
    if n < w:
        return w, np.zeros(0, dtype=np.bool_)
    sg, _ = subwindow_spread(gyro, m, n_subwindows)
    sa, ma = subwindow_spread(acc, m, n_subwindows)
    norm_ok = np.abs(np.linalg.norm(ma, axis=1) - gravity_m_s2) < max_norm_fraction * gravity_m_s2
    # Steps i .. i + w - 2 lie inside the window starting at sample i.
    gaps = np.r_[0, np.cumsum(np.diff(t_ns) > round(max_gap_s * 1e9))]
    no_gap = gaps[w - 1 :] == gaps[: n - w + 1]
    return w, (sg < eps_gyro_rad_s) & (sa < eps_acc_m_s2) & norm_ok & no_gap


def detect_static_start(
    t_ns: Int64[np.ndarray, " N"],
    gyro: Float64[np.ndarray, "N 3"],
    acc: Float64[np.ndarray, "N 3"],
    *,
    window_s: float,
    n_subwindows: int,
    eps_gyro_rad_s: float,
    eps_acc_m_s2: float,
    max_norm_fraction: float,
    max_gap_s: float,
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

    Raises:
        StaticStartError: the interval's mean acceleration is zero or non-finite,
            so neither gravity nor R_0 can be estimated.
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
    if not np.isfinite(norm) or norm <= 0.0:
        raise StaticStartError(
            f"mean acceleration over the start interval is {ma.tolist()} m/s^2: "
            "no gravity direction (is the accelerometer stream all zeros?)"
        )
    ba = ma - gravity_m_s2 * ma / norm
    r0 = rotation_between(ma, np.array([0.0, 0.0, 1.0]))
    return StaticStart(found, int(t_ns[s]), int(t_ns[e - 1]), bg, ba, ma, r0)
