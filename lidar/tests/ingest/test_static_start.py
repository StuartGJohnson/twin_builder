"""Static-start tests, spec sec:static-start (eq:static-test)."""

from __future__ import annotations

import numpy as np

from twinlidar.conventions import so3_exp
from twinlidar.ingest.config import load_ingest_config
from twinlidar.ingest.static_start import StaticStart, detect_static_start

G = 9.80665
GYRO_BIAS = np.array([0.003, -0.002, 0.006])


def _detect(t: np.ndarray, gyro: np.ndarray, acc: np.ndarray) -> StaticStart:
    ss = load_ingest_config().static_start
    return detect_static_start(
        t,
        gyro,
        acc,
        window_s=ss.window_s,
        eps_gyro_rad_s=ss.eps_gyro_rad_s,
        eps_acc_m_s2=ss.eps_acc_m_s2,
        max_norm_fraction=ss.max_norm_fraction,
        fallback_duration_s=ss.fallback_duration_s,
        gravity_m_s2=ss.gravity_m_s2,
    )


def _imu(
    n: int, seed: int, acc_scale: float = 1.0, gyro_noise: float = 0.017, acc_noise: float = 0.19
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IMU at rest at 250 Hz, noise per axis like the reference L2 (RMS spread 0.03 / 0.33)."""
    rng = np.random.default_rng(seed)
    t = (np.arange(n) * 4_000_000).astype(np.int64)
    tilt = so3_exp(np.array([0.1, -0.2, 0.0]))  # R_WB
    acc = acc_scale * (tilt.T @ np.array([0.0, 0.0, G])) + rng.normal(0, acc_noise, (n, 3))
    gyro = GYRO_BIAS + rng.normal(0, gyro_noise, (n, 3))
    return t, gyro, acc


def test_static_start_found_at_l2_noise_levels() -> None:
    t, gyro, acc = _imu(1000, 0)
    gyro[400:] += np.sin(np.arange(600) * 0.05)[:, None] * 0.8  # moves after 1.6 s
    ss = _detect(t, gyro, acc)
    assert ss.found
    assert ss.t_start_ns == 0
    # The interval may run into a slow motion onset by part of a window: with
    # eps_omega at 3x the L2's noise, the first ~30 ms of a ramp still pass.
    assert t[400] - 1 <= ss.t_end_ns <= t[425]
    np.testing.assert_allclose(ss.gyro_bias, GYRO_BIAS, atol=6e-3)
    up = ss.r0 @ ss.mean_acc
    np.testing.assert_allclose(up / np.linalg.norm(up), [0, 0, 1], atol=1e-12)


def test_uncalibrated_scale_detected_and_bias_initialised() -> None:
    """A 3.5% accelerometer scale error (as on our L2) still passes; b_a takes the excess."""
    t, gyro, acc = _imu(1000, 1, acc_scale=1.035)
    ss = _detect(t, gyro, acc)
    assert ss.found
    # b_a = a_mean - g a_mean/|a_mean|: along gravity, magnitude |a_mean| - g ~ 0.035 g.
    assert abs(float(np.linalg.norm(ss.acc_bias)) - 0.035 * G) < 0.03
    np.testing.assert_allclose(
        ss.acc_bias / np.linalg.norm(ss.acc_bias),
        ss.mean_acc / np.linalg.norm(ss.mean_acc),
        atol=1e-12,
    )


def test_static_start_later_in_recording() -> None:
    t, gyro, acc = _imu(1000, 2)
    gyro[:100] += 0.5 * np.sin(np.arange(100) * 0.3)[:, None]  # shaking for 0.4 s, then still
    ss = _detect(t, gyro, acc)
    assert ss.found
    assert t[90] <= ss.t_start_ns <= t[110]


def test_fallback_when_never_still() -> None:
    t, gyro, acc = _imu(1000, 3)
    gyro += 0.4 * np.sin(np.arange(1000) * 0.2)[:, None]
    ss = _detect(t, gyro, acc)
    assert not ss.found
    assert ss.t_end_ns - ss.t_start_ns <= 1_000_000_000


def test_wrong_units_rejected_by_norm_check() -> None:
    """Readings in g (|a| ~ 1) fail the sanity check |  |a_mean| - g | < 0.05 g."""
    t, gyro, acc = _imu(1000, 4, acc_noise=0.01)
    ss = _detect(t, gyro, acc / G)
    assert not ss.found
