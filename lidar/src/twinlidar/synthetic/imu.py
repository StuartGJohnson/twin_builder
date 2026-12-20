"""IMU synthesis (sec:synthetic, Sensor synthesis; eq:acc-model, eq:gyro-model).

Biases are piecewise linear between knots every ``bias_knot_dt_s`` joined by random
walks with the Chapter 4 densities, so the truth is exactly the bias model of
sec:imu-residuals. White noise has variance sigma^2 / dt_imu per sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar.synthetic.config import ImuConfig
from twinlidar.trajectory import Spline, bias_at, evaluate


@dataclass(frozen=True)
class ImuTruth:
    """Synthesised IMU samples and their bias truth.

    Attributes:
        t_ns: sample times (ns, host clock = IMU clock), shape (M,).
        gyro: measured angular velocity (rad/s, B), shape (M, 3).
        acc: measured specific force (m/s^2, B), shape (M, 3).
        bias_t_ns: bias knot times (ns), shape (L,).
        bias_gyro: gyro bias knots (rad/s), shape (L, 3).
        bias_acc: accelerometer bias knots (m/s^2), shape (L, 3).
    """

    t_ns: Int64[np.ndarray, " M"]
    gyro: Float64[np.ndarray, "M 3"]
    acc: Float64[np.ndarray, "M 3"]
    bias_t_ns: Int64[np.ndarray, " L"]
    bias_gyro: Float64[np.ndarray, "L 3"]
    bias_acc: Float64[np.ndarray, "L 3"]


def imu_times(t0_ns: int, duration_s: float, rate_hz: float) -> Int64[np.ndarray, " M"]:
    """Sample times t0 + k / rate (ns) inside [t0, t0 + duration)."""
    n = math.ceil(duration_s * rate_hz)
    t = t0_ns + np.rint(np.arange(n) * (1e9 / rate_hz)).astype(np.int64)
    return t[t < t0_ns + round(duration_s * 1e9)]


def synthesise_imu(
    cfg: ImuConfig,
    spline: Spline,
    t0_ns: int,
    duration_s: float,
    rng: np.random.Generator,
    noise: bool = True,
) -> ImuTruth:
    """IMU readings from the truth spline (eq:acc-model, eq:gyro-model).

    With ``noise=False`` the white noise and bias walk are off (biases stay at
    their initial values); used to check that IMU residuals vanish on the truth.
    """
    t = imu_times(t0_ns, duration_s, cfg.rate_hz)
    dtb_ns = round(cfg.bias_knot_dt_s * 1e9)
    n_b = math.ceil(duration_s / cfg.bias_knot_dt_s) + 3
    bias_t = t0_ns - dtb_ns + np.arange(n_b, dtype=np.int64) * dtb_ns
    walk_scale = math.sqrt(cfg.bias_knot_dt_s) if noise else 0.0
    steps_g = rng.normal(0.0, cfg.gyro_bias_walk * walk_scale, (n_b - 1, 3))
    steps_a = rng.normal(0.0, cfg.acc_bias_walk * walk_scale, (n_b - 1, 3))
    bg = np.asarray(cfg.gyro_bias0) + np.vstack([np.zeros(3), np.cumsum(steps_g, axis=0)])
    ba = np.asarray(cfg.acc_bias0) + np.vstack([np.zeros(3), np.cumsum(steps_a, axis=0)])

    st = evaluate(spline, t)
    g_w = np.array([0.0, 0.0, -cfg.gravity_m_s2])  # sec:gravity
    f_b = np.einsum("nji,nj->ni", st.r, st.a - g_w)  # R^T (a - g)
    sq = math.sqrt(cfg.rate_hz) if noise else 0.0  # sigma / sqrt(dt)
    gyro = (
        st.omega_b
        + bias_at(bias_t, bg, t)
        + rng.normal(0.0, cfg.gyro_noise_density * sq, st.p.shape)
    )
    acc = f_b + bias_at(bias_t, ba, t) + rng.normal(0.0, cfg.acc_noise_density * sq, st.p.shape)
    return ImuTruth(t, gyro, acc, bias_t, bg, ba)
