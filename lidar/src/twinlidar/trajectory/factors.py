"""GTSAM factors on the spline (spec Chapter 4 implementation box, Appendix A).

Keys (Appendix A, GTSAM mapping): pose knots ``X(k)`` (Pose3), bias knots ``B(l)``
(imuBias::ConstantBias, tangent [acc; gyro]), extrinsic ``E`` = T_BL (Pose3) and
clock offset ``D`` = delta_LB (Vector1, s).

The custom factors are ``gtsam.CustomFactor`` objects whose error functions call the
NumPy reference residuals of :mod:`twinlidar.trajectory.residuals` with their
analytic Jacobians. IMU samples are grouped per knot interval and bias interval
(implementation box: "per IMU sample, or grouped per knot interval"), so each
factor touches four pose knots and two bias knots. A C++ port follows only if
profiling shows the need (sec:language-split).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar import _libs
from twinlidar.trajectory.config import ImuNoiseConfig, PriorsConfig
from twinlidar.trajectory.residuals import (
    BiasKnots,
    accel_residual,
    gyro_residual,
    knot_smoothness_residual,
    pose_residual,
)
from twinlidar.trajectory.spline import Spline, segment


def _symbol(c: str, j: int) -> int:
    """GTSAM Symbol key: character in the top 8 bits, index below (gtsam::Symbol)."""
    return (ord(c) << 56) | j


def pose_key(k: int) -> int:
    """Key ``X(k)`` of pose knot k."""
    return _symbol("x", k)


def bias_key(l_idx: int) -> int:
    """Key ``B(l)`` of bias knot l."""
    return _symbol("b", l_idx)


EXTRINSIC_KEY: int = _symbol("e", 0)  # E = T_BL
CLOCK_KEY: int = _symbol("d", 0)  # D = delta_LB (s)


# --- conversions between knot arrays and gtsam.Values ------------------------------


def insert_spline(values: Any, spline: Spline) -> None:  # Any: gtsam.Values
    """Insert every pose knot of ``spline`` as ``X(k)``."""
    gtsam = _libs.gtsam()
    for k in range(spline.n_knots):
        values.insert(pose_key(k), gtsam.Pose3(gtsam.Rot3(spline.r[k]), spline.p[k]))


def insert_bias(values: Any, bias: BiasKnots) -> None:  # Any: gtsam.Values
    """Insert every bias knot of ``bias`` as ``B(l)``."""
    gtsam = _libs.gtsam()
    for l_idx in range(bias.n_knots):
        values.insert(
            bias_key(l_idx), gtsam.imuBias.ConstantBias(bias.acc[l_idx], bias.gyro[l_idx])
        )


def _poses(values: Any, keys: list[int]) -> tuple[np.ndarray, np.ndarray]:  # Any: gtsam.Values
    r = np.empty((len(keys), 3, 3))
    p = np.empty((len(keys), 3))
    for i, key in enumerate(keys):
        pose = values.atPose3(key)
        r[i] = np.asarray(pose.rotation().matrix(), dtype=np.float64)
        p[i] = np.asarray(pose.translation(), dtype=np.float64)
    return r, p


def _biases(values: Any, keys: list[int]) -> tuple[np.ndarray, np.ndarray]:  # Any: gtsam.Values
    g = np.empty((len(keys), 3))
    a = np.empty((len(keys), 3))
    for i, key in enumerate(keys):
        b = values.atConstantBias(key)
        g[i] = np.asarray(b.gyroscope(), dtype=np.float64)
        a[i] = np.asarray(b.accelerometer(), dtype=np.float64)
    return g, a


def spline_from_values(values: Any, template: Spline) -> Spline:  # Any: gtsam.Values
    """Read the pose knots ``X(0..N-1)`` back into a :class:`Spline` on ``template``'s grid."""
    r, p = _poses(values, [pose_key(k) for k in range(template.n_knots)])
    return Spline(t0_ns=template.t0_ns, dt_ns=template.dt_ns, r=r, p=p)


def bias_from_values(values: Any, template: BiasKnots) -> BiasKnots:  # Any: gtsam.Values
    """Read the bias knots ``B(0..L-1)`` back on ``template``'s grid."""
    g, a = _biases(values, [bias_key(l_idx) for l_idx in range(template.n_knots)])
    return BiasKnots(t0_ns=template.t0_ns, dt_ns=template.dt_ns, gyro=g, acc=a)


# --- grouping ------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleGroup:
    """Samples sharing a knot interval k (and a bias interval l, or -1 if unused).

    Attributes:
        k: spline segment; the factor touches knots k-1 .. k+2.
        l_idx: bias interval; the factor touches bias knots l, l+1 (-1: no biases).
        index: indices of the samples in the caller's arrays, shape (n,).
    """

    k: int
    l_idx: int
    index: Int64[np.ndarray, " n"]


def group_samples(
    spline: Spline, t_ns: Int64[np.ndarray, " M"], bias: BiasKnots | None = None
) -> list[SampleGroup]:
    """Group sample times by spline segment and, if ``bias`` is given, bias interval.

    Raises:
        ValueError: a time outside the spline or bias interval.
    """
    t = np.asarray(t_ns, dtype=np.int64)
    k, _ = segment(spline, t)
    l_idx = bias.locate(t)[0] if bias is not None else np.full_like(k, -1)
    pair = np.c_[k, l_idx]
    uniq, inverse = np.unique(pair, axis=0, return_inverse=True)
    order = np.argsort(inverse.ravel(), kind="stable")
    group_of: Int64[np.ndarray, " M"] = np.asarray(inverse, dtype=np.int64).ravel()[order]
    bounds = np.searchsorted(group_of, np.arange(int(uniq.shape[0]) + 1))
    return [
        SampleGroup(int(uniq[g, 0]), int(uniq[g, 1]), order[bounds[g] : bounds[g + 1]])
        for g in range(uniq.shape[0])
    ]


def _local_spline(values: Any, keys: list[int], t0_ns: int, dt_ns: int) -> Spline:  # Any: Values
    r, p = _poses(values, keys)
    return Spline(t0_ns=t0_ns, dt_ns=dt_ns, r=r, p=p)


def _local_bias(values: Any, keys: list[int], t0_ns: int, dt_ns: int) -> BiasKnots:  # Any
    g, a = _biases(values, keys)
    return BiasKnots(t0_ns=t0_ns, dt_ns=dt_ns, gyro=g, acc=a)


# --- IMU factors (sec:imu-residuals) ---------------------------------------------------


def imu_sigmas(noise: ImuNoiseConfig, dt_imu_s: float) -> tuple[float, float]:
    """Per-sample sigmas sigma / sqrt(dt_imu) of gyro (rad/s) and accel (m/s^2)."""
    s = 1.0 / math.sqrt(dt_imu_s)
    return noise.gyro_density * s, noise.acc_density * s


def _imu_factor(
    spline: Spline,
    bias: BiasKnots,
    group: SampleGroup,
    t_ns: Int64[np.ndarray, " M"],
    meas: Float64[np.ndarray, "M 3"],
    sigma: float,
    gravity_m_s2: float | None,
) -> Any:  # Any: gtsam.CustomFactor
    gtsam = _libs.gtsam()
    k, l_idx = group.k, group.l_idx
    t = np.asarray(t_ns, dtype=np.int64)[group.index]
    z = np.asarray(meas, dtype=np.float64)[group.index]
    knot_keys = [pose_key(k - 1 + i) for i in range(4)]
    b_keys = [bias_key(l_idx), bias_key(l_idx + 1)]
    t0_local = spline.t0_ns + (k - 1) * spline.dt_ns  # local knot 0 = global knot k-1
    b0_local = bias.t0_ns + l_idx * bias.dt_ns
    dt_ns, bdt_ns = spline.dt_ns, bias.dt_ns

    def error(_: Any, values: Any, jacobians: Any) -> np.ndarray:  # Any: GTSAM callback
        sp = _local_spline(values, knot_keys, t0_local, dt_ns)
        bk = _local_bias(values, b_keys, b0_local, bdt_ns)
        res = (
            gyro_residual(sp, bk, t, z)
            if gravity_m_s2 is None
            else accel_residual(sp, bk, t, z, gravity_m_s2)
        )
        if jacobians is not None:
            for i in range(4):
                jacobians[i] = res.d_knots[:, i].reshape(-1, 6)
            for j in range(2):
                jacobians[4 + j] = res.d_bias[:, j].reshape(-1, 6)
        return res.r.reshape(-1)

    noise = gtsam.noiseModel.Isotropic.Sigma(3 * t.shape[0], sigma)
    return gtsam.CustomFactor(noise, [*knot_keys, *b_keys], error)


def spline_gyro_factor(
    spline: Spline,
    bias: BiasKnots,
    group: SampleGroup,
    t_ns: Int64[np.ndarray, " M"],
    gyro: Float64[np.ndarray, "M 3"],
    sigma_rad_s: float,
) -> Any:  # Any: gtsam.CustomFactor
    """SplineGyroFactor: eq:gyro-residual for the samples of one group.

    Args:
        spline: defines the knot grid (t0, dt); knot values come from the Values.
        bias: defines the bias grid; knot values come from the Values.
        group: the samples (from :func:`group_samples` with ``bias``).
        t_ns: all IMU times (ns), shape (M,).
        gyro: all gyro readings (rad/s, B), shape (M, 3).
        sigma_rad_s: per-sample sigma, sigma_g / sqrt(dt_imu).
    """
    return _imu_factor(spline, bias, group, t_ns, gyro, sigma_rad_s, None)


def spline_accel_factor(
    spline: Spline,
    bias: BiasKnots,
    group: SampleGroup,
    t_ns: Int64[np.ndarray, " M"],
    acc: Float64[np.ndarray, "M 3"],
    sigma_m_s2: float,
    gravity_m_s2: float,
) -> Any:  # Any: gtsam.CustomFactor
    """SplineAccelFactor: eq:acc-residual for the samples of one group.

    Arguments as :func:`spline_gyro_factor`; ``acc`` is specific force (m/s^2, B),
    ``sigma_m_s2`` = sigma_a / sqrt(dt_imu) and ``gravity_m_s2`` is g (sec:gravity).
    """
    return _imu_factor(spline, bias, group, t_ns, acc, sigma_m_s2, gravity_m_s2)


def add_imu_factors(
    graph: Any,  # Any: gtsam.NonlinearFactorGraph
    spline: Spline,
    bias: BiasKnots,
    t_ns: Int64[np.ndarray, " M"],
    gyro: Float64[np.ndarray, "M 3"],
    acc: Float64[np.ndarray, "M 3"],
    noise: ImuNoiseConfig,
    gravity_m_s2: float,
) -> int:
    """Add grouped gyro and accel factors for every IMU sample; return the group count.

    dt_imu is the median sample interval of ``t_ns``.
    """
    t = np.asarray(t_ns, dtype=np.int64)
    dt_imu = float(np.median(np.diff(t))) * 1e-9
    sg, sa = imu_sigmas(noise, dt_imu)
    groups = group_samples(spline, t, bias)
    for g in groups:
        graph.add(spline_gyro_factor(spline, bias, g, t, gyro, sg))
        graph.add(spline_accel_factor(spline, bias, g, t, acc, sa, gravity_m_s2))
    return len(groups)


def add_bias_random_walk(
    graph: Any,  # Any: gtsam.NonlinearFactorGraph
    bias: BiasKnots,
    noise: ImuNoiseConfig,
) -> None:
    """Bias random walk r_b = b_{l+1} - b_l, Sigma_b = sigma_bw^2 dt_b I (sec:imu-residuals).

    BetweenFactor<ConstantBias>; tangent order [acc; gyro].
    """
    gtsam = _libs.gtsam()
    s = math.sqrt(bias.dt_ns * 1e-9)
    sigmas = np.r_[np.full(3, noise.acc_bias_walk * s), np.full(3, noise.gyro_bias_walk * s)]
    model = gtsam.noiseModel.Diagonal.Sigmas(sigmas)
    zero = gtsam.imuBias.ConstantBias()
    for l_idx in range(bias.n_knots - 1):
        graph.add(
            gtsam.BetweenFactorConstantBias(bias_key(l_idx), bias_key(l_idx + 1), zero, model)
        )


# --- pose factor (sec:spline-fit) ---------------------------------------------------------


def pose_sqrt_information(
    cov: Float64[np.ndarray, "M 6 6"],
) -> Float64[np.ndarray, "M 6 6"]:
    """Upper-triangular W with W^T W = Sigma^-1, per sample ([phi; rho] ordering)."""
    info = np.linalg.inv(np.asarray(cov, dtype=np.float64))
    return np.swapaxes(np.linalg.cholesky(info), -1, -2)


def spline_pose_factor(
    spline: Spline,
    group: SampleGroup,
    t_ns: Int64[np.ndarray, " M"],
    poses: Float64[np.ndarray, "M 4 4"],
    sqrt_info: Float64[np.ndarray, "M 6 6"],
) -> Any:  # Any: gtsam.CustomFactor
    """Whitened pose terms ||Log(T_WB(tau_s)^-1 T_s)||^2_{Sigma_s} of one segment (sec:spline-fit).

    Args:
        spline: defines the knot grid.
        group: the samples (from :func:`group_samples` without biases).
        t_ns: all sample times (ns), shape (M,).
        poses: all sample poses T_WB, shape (M, 4, 4).
        sqrt_info: all whitening matrices (:func:`pose_sqrt_information`), shape (M, 6, 6).
    """
    gtsam = _libs.gtsam()
    k = group.k
    t = np.asarray(t_ns, dtype=np.int64)[group.index]
    ts = np.asarray(poses, dtype=np.float64)[group.index]
    w = np.asarray(sqrt_info, dtype=np.float64)[group.index]
    knot_keys = [pose_key(k - 1 + i) for i in range(4)]
    t0_local = spline.t0_ns + (k - 1) * spline.dt_ns
    dt_ns = spline.dt_ns

    def error(_: Any, values: Any, jacobians: Any) -> np.ndarray:  # Any: GTSAM callback
        res = pose_residual(_local_spline(values, knot_keys, t0_local, dt_ns), t, ts)
        if jacobians is not None:
            d = np.einsum("mab,mkbc->mkac", w, res.d_knots)
            for i in range(4):
                jacobians[i] = d[:, i].reshape(-1, 6)
        return np.einsum("mab,mb->ma", w, res.r).reshape(-1)

    return gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(6 * t.shape[0]), knot_keys, error)


# --- knot smoothness (eq:knot-smooth) ----------------------------------------------------


def knot_smoothness_factor(
    k: int, dt_s: float, sigma_rot_rad_s2: float, sigma_acc_m_s2: float
) -> Any:  # Any: gtsam.CustomFactor
    """Smoothness prior on knots k-1, k, k+1 (eq:knot-smooth).

    Sigma_s = diag(sigma_alpha^2 dt^4 I, sigma_acc^2 dt^4 I).

    Args:
        k: the middle knot (1 .. N-2).
        dt_s: knot spacing (s).
        sigma_rot_rad_s2: sigma_alpha (rad/s^2).
        sigma_acc_m_s2: sigma_acc (m/s^2).
    """
    gtsam = _libs.gtsam()
    keys = [pose_key(k - 1), pose_key(k), pose_key(k + 1)]
    dt2 = dt_s * dt_s

    def error(_: Any, values: Any, jacobians: Any) -> np.ndarray:  # Any: GTSAM callback
        r, p = _poses(values, keys)
        res = knot_smoothness_residual(r[None], p[None])
        if jacobians is not None:
            for i in range(3):
                jacobians[i] = res.d_knots[0, i]
        return res.r[0]

    sig = np.r_[np.full(3, sigma_rot_rad_s2 * dt2), np.full(3, sigma_acc_m_s2 * dt2)]
    return gtsam.CustomFactor(gtsam.noiseModel.Diagonal.Sigmas(sig), keys, error)


def add_knot_smoothness(
    graph: Any,  # Any: gtsam.NonlinearFactorGraph
    spline: Spline,
    sigma_rot_rad_s2: float,
    sigma_acc_m_s2: float,
) -> None:
    """Add eq:knot-smooth for every interior knot k = 1 .. N-2 of ``spline``'s grid."""
    dt_s = spline.dt_ns * 1e-9
    for k in range(1, spline.n_knots - 1):
        graph.add(knot_smoothness_factor(k, dt_s, sigma_rot_rad_s2, sigma_acc_m_s2))


# --- priors (Chapter 4, Priors) -------------------------------------------------------------


def gauge_prior(
    t_wb0: Float64[np.ndarray, "4 4"], priors: PriorsConfig, key: int | None = None
) -> Any:  # Any: gtsam.PriorFactorPose3
    """Gauge prior on knot 0 (sec:gauge, eq:gauge-prior): position and yaw pinned,
    roll and pitch loose.

    Roll, pitch and yaw are rotations about the *world* axes: a right perturbation
    delta of the knot rotates it by R0 delta in W. The information is therefore
    R0^T diag(1/s_tilt^2, 1/s_tilt^2, 1/s_yaw^2) R0 on the rotation block, and
    1/s_p^2 I on the translation (isotropic, so the frame does not matter).

    Args:
        t_wb0: the anchored pose of knot 0 (its yaw and position are fixed).
        priors: sigmas.
        key: the knot key (default ``X(0)``).
    """
    gtsam = _libs.gtsam()
    t = np.asarray(t_wb0, dtype=np.float64)
    r0 = t[:3, :3]
    tilt, yaw = priors.gauge_tilt_sigma_rad, priors.gauge_yaw_sigma_rad
    lam = np.diag([tilt**-2, tilt**-2, yaw**-2])
    info = np.zeros((6, 6))
    info[:3, :3] = r0.T @ lam @ r0
    info[3:, 3:] = np.eye(3) * priors.gauge_position_sigma_m**-2
    model = gtsam.noiseModel.Gaussian.Information(info)
    return gtsam.PriorFactorPose3(pose_key(0) if key is None else key, gtsam.Pose3(t), model)


def extrinsic_prior(t_bl: Float64[np.ndarray, "4 4"], priors: PriorsConfig) -> Any:  # Any: GTSAM
    """Prior on E = T_BL (sec:extrinsic): rotation sigma in degrees, translation in m."""
    gtsam = _libs.gtsam()
    sig = np.r_[
        np.full(3, math.radians(priors.extrinsic_rotation_sigma_deg)),
        np.full(3, priors.extrinsic_translation_sigma_m),
    ]
    return gtsam.PriorFactorPose3(
        EXTRINSIC_KEY,
        gtsam.Pose3(np.asarray(t_bl, dtype=np.float64)),
        gtsam.noiseModel.Diagonal.Sigmas(sig),
    )


def clock_offset_prior(priors: PriorsConfig) -> Any:  # Any: gtsam.PriorFactorVector
    """Zero-mean prior on D = delta_LB (s), sec:clock-model."""
    gtsam = _libs.gtsam()
    return gtsam.PriorFactorVector(
        CLOCK_KEY,
        np.zeros(1),
        gtsam.noiseModel.Isotropic.Sigma(1, priors.clock_offset_sigma_s),
    )
