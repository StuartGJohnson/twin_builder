"""Fitting a spline to discrete poses (sec:spline-fit)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar import _libs
from twinlidar.conventions import GRAVITY
from twinlidar.trajectory.config import TrajectoryConfig
from twinlidar.trajectory.factors import (
    add_bias_random_walk,
    add_imu_factors,
    add_knot_smoothness,
    bias_from_values,
    group_samples,
    insert_bias,
    insert_spline,
    pose_sqrt_information,
    spline_from_values,
    spline_pose_factor,
)
from twinlidar.trajectory.residuals import BiasKnots
from twinlidar.trajectory.spline import Spline


@dataclass(frozen=True)
class ImuSamples:
    """IMU readings on the IMU clock.

    Attributes:
        t_ns: sample times (ns), shape (M,).
        gyro: angular velocity (rad/s, B), shape (M, 3).
        acc: specific force (m/s^2, B), shape (M, 3).
    """

    t_ns: Int64[np.ndarray, " M"]
    gyro: Float64[np.ndarray, "M 3"]
    acc: Float64[np.ndarray, "M 3"]


@dataclass(frozen=True)
class FitResult:
    """Result of :func:`fit_to_poses`.

    Attributes:
        spline: fitted pose knots of T_WB.
        bias: fitted bias knots (zeros-sized if no IMU was given).
        initial_error: graph error (0.5 sum of squared whitened residuals) at the start.
        final_error: graph error at the solution.
        iterations: Levenberg-Marquardt iterations.
        imu_used: IMU samples inside the spline interval; others are ignored, and
            all are ignored if fewer than two are inside.
        imu_gaps_ns: stretches of the fitted interval [t_start, t_end) longer than
            ``cfg.fit.imu_gap_flag_s`` with no IMU sample used, as (start, end) ns,
            shape (K, 2); uncovered ends count. Only the smoothness prior bridges them.
        flags: ``"imu_gap"`` if any such gap exists (sec:spline-fit, for the health report).
    """

    spline: Spline
    bias: BiasKnots
    initial_error: float
    final_error: float
    iterations: int
    imu_used: int
    imu_gaps_ns: Int64[np.ndarray, "K 2"]
    flags: tuple[str, ...]


def imu_gaps(
    t_start_ns: int, t_end_ns: int, imu_t_ns: Int64[np.ndarray, " M"], min_gap_s: float
) -> Int64[np.ndarray, "K 2"]:
    """Stretches of [t_start, t_end) longer than ``min_gap_s`` without IMU samples.

    Args:
        t_start_ns: start of the interval (ns).
        t_end_ns: end of the interval (ns).
        imu_t_ns: sorted IMU times inside the interval (ns), shape (M,).
        min_gap_s: report gaps strictly longer than this (s).

    Returns:
        (start, end) pairs (ns), shape (K, 2): consecutive samples, or an interval
        end and the nearest sample (the whole interval if there are no samples).
    """
    edges = np.r_[np.int64(t_start_ns), np.asarray(imu_t_ns, dtype=np.int64), np.int64(t_end_ns)]
    long = np.diff(edges) > round(min_gap_s * 1e9)
    return np.stack([edges[:-1][long], edges[1:][long]], axis=-1).astype(np.int64)


def fit_grid(t_first_ns: int, t_last_ns: int, dt_ns: int) -> tuple[int, int]:
    """Knot grid (t0_ns, n_knots) whose defined interval starts at ``t_first_ns`` and
    contains ``t_last_ns`` (sec:knots: segment k in [1, N-3])."""
    t0 = t_first_ns - dt_ns
    n = (t_last_ns - t_first_ns) // dt_ns + 4
    return int(t0), int(n)


def initial_knots(
    t0_ns: int,
    dt_ns: int,
    n_knots: int,
    t_ns: Int64[np.ndarray, " M"],
    poses: Float64[np.ndarray, "M 4 4"],
) -> Spline:
    """Each knot set to the sample pose nearest its knot time (sec:spline-fit)."""
    t = np.asarray(t_ns, dtype=np.int64)
    knot_t = t0_ns + np.arange(n_knots, dtype=np.int64) * dt_ns
    j = np.clip(np.searchsorted(t, knot_t), 1, t.shape[0] - 1)
    nearest = np.where(knot_t - t[j - 1] <= t[j] - knot_t, j - 1, j)
    if t.shape[0] == 1:
        nearest = np.zeros(n_knots, dtype=np.int64)
    ps = np.asarray(poses, dtype=np.float64)[nearest]
    return Spline(t0_ns=t0_ns, dt_ns=dt_ns, r=ps[:, :3, :3].copy(), p=ps[:, :3, 3].copy())


def fit_to_poses(
    t_ns: Int64[np.ndarray, " M"],
    poses: Float64[np.ndarray, "M 4 4"],
    cfg: TrajectoryConfig,
    imu: ImuSamples | None = None,
    pose_cov: Float64[np.ndarray, "M 6 6"] | None = None,
    bias_t0_ns: int | None = None,
    initial_gyro_bias: Float64[np.ndarray, "3"] | None = None,
    initial_acc_bias: Float64[np.ndarray, "3"] | None = None,
    gravity_m_s2: float = GRAVITY,
    grid: tuple[int, int] | None = None,
) -> FitResult:
    """Fit a spline to poses T_s of B in W at times tau_s, with IMU terms (sec:spline-fit).

    Minimises sum_s ||Log(T_WB(tau_s)^-1 T_s)||^2_{Sigma_s} + sum_m (||r_g||^2 + ||r_a||^2)
    plus the bias random walk and the knot smoothness prior (eq:knot-smooth, always
    added), by Levenberg-Marquardt from knots set to the nearest sample pose. The
    poses define the gauge, so no gauge prior is added. IMU gaps longer than
    ``cfg.fit.imu_gap_flag_s`` are reported (sec:spline-fit, Details of the fit).

    Args:
        t_ns: sample times (ns, IMU clock), strictly increasing, shape (M,).
        poses: T_WB samples, shape (M, 4, 4); W is gravity aligned (z up).
        cfg: knot spacings, IMU noise and solver settings.
        imu: IMU readings; samples outside the spline interval are ignored.
        pose_cov: Sigma_s per sample, [phi; rho] ordering (rad^2, m^2), shape (M, 6, 6);
            default diagonal from ``cfg.fit``.
        bias_t0_ns: time of bias knot 0 (ns); default the first IMU sample used.
        initial_gyro_bias: initial gyro bias (rad/s); default zero.
        initial_acc_bias: initial accelerometer bias (m/s^2); default zero.
        gravity_m_s2: g (sec:gravity).
        grid: (t0_ns, n_knots) of an existing knot grid tau_k = tau_s + k dt (sec:knots),
            e.g. the session's; its spacing must be ``cfg.knots.dt_s``. Default: a new
            grid with tau_1 at the first sample and the last sample in segment N-3.

    Raises:
        ValueError: fewer than two samples, times not increasing, samples outside
            ``grid``, or ``bias_t0_ns`` after the first IMU sample used.
    """
    gtsam = _libs.gtsam()
    t = np.asarray(t_ns, dtype=np.int64)
    ps = np.asarray(poses, dtype=np.float64)
    if t.shape[0] < 2 or bool(np.any(np.diff(t) <= 0)):
        raise ValueError("need at least two samples with strictly increasing times")
    dt_ns = round(cfg.knots.dt_s * 1e9)
    t0, n = fit_grid(int(t[0]), int(t[-1]), dt_ns) if grid is None else grid
    if grid is not None and not (t0 + dt_ns <= int(t[0]) and int(t[-1]) < t0 + (n - 2) * dt_ns):
        raise ValueError("pose samples outside the defined interval of the given grid")
    spline0 = initial_knots(t0, dt_ns, n, t, ps)

    if pose_cov is None:
        sig = np.r_[
            np.full(3, cfg.fit.pose_rotation_sigma_rad),
            np.full(3, cfg.fit.pose_translation_sigma_m),
        ]
        pose_cov = np.broadcast_to(np.diag(sig**2), (t.shape[0], 6, 6))
    w = pose_sqrt_information(pose_cov)

    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    insert_spline(values, spline0)
    for g in group_samples(spline0, t):
        graph.add(spline_pose_factor(spline0, g, t, ps, w))
    add_knot_smoothness(
        graph, spline0, cfg.fit.smooth_rot_sigma_rad_s2, cfg.fit.smooth_acc_sigma_m_s2
    )

    imu_used = 0
    imu_t_used = np.zeros(0, dtype=np.int64)
    bias0 = BiasKnots(t0_ns=int(t[0]), dt_ns=1, gyro=np.zeros((0, 3)), acc=np.zeros((0, 3)))
    if imu is not None:
        ti = np.asarray(imu.t_ns, dtype=np.int64)
        keep = (ti >= spline0.t_start_ns) & (ti < spline0.t_end_ns)
        imu_used = int(np.count_nonzero(keep))
        if imu_used >= 2:
            imu_t_used = ti[keep]
            bdt_ns = round(cfg.knots.bias_dt_s * 1e9)
            b0 = int(ti[keep][0]) if bias_t0_ns is None else int(bias_t0_ns)
            if b0 > int(ti[keep][0]):
                raise ValueError("bias_t0_ns is after the first IMU sample used")
            n_b = math.ceil((int(ti[keep][-1]) - b0) / bdt_ns) + 1
            n_b = max(n_b, 2)
            bg = np.zeros(3) if initial_gyro_bias is None else np.asarray(initial_gyro_bias)
            ba = np.zeros(3) if initial_acc_bias is None else np.asarray(initial_acc_bias)
            bias0 = BiasKnots(
                t0_ns=b0,
                dt_ns=bdt_ns,
                gyro=np.tile(bg.astype(np.float64), (n_b, 1)),
                acc=np.tile(ba.astype(np.float64), (n_b, 1)),
            )
            insert_bias(values, bias0)
            add_imu_factors(
                graph,
                spline0,
                bias0,
                ti[keep],
                np.asarray(imu.gyro, dtype=np.float64)[keep],
                np.asarray(imu.acc, dtype=np.float64)[keep],
                cfg.imu_noise,
                gravity_m_s2,
            )
            add_bias_random_walk(graph, bias0, cfg.imu_noise)

    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(cfg.fit.max_iterations)
    params.setRelativeErrorTol(cfg.fit.relative_error_tol)
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, values, params)
    initial_error = float(graph.error(values))
    result = optimizer.optimize()
    bias = bias_from_values(result, bias0) if bias0.n_knots else bias0
    gaps = imu_gaps(spline0.t_start_ns, spline0.t_end_ns, imu_t_used, cfg.fit.imu_gap_flag_s)
    return FitResult(
        spline=spline_from_values(result, spline0),
        bias=bias,
        initial_error=initial_error,
        final_error=float(graph.error(result)),
        iterations=int(optimizer.iterations()),
        imu_used=imu_used,
        imu_gaps_ns=gaps,
        flags=("imu_gap",) if gaps.shape[0] else (),
    )
