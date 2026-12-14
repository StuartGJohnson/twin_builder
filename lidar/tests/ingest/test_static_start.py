"""Static-start tests, spec sec:static-start (eq:static-test)."""

from __future__ import annotations

import numpy as np
import pytest

from twinlidar.conventions import so3_exp
from twinlidar.ingest.config import load_ingest_config
from twinlidar.ingest.static_start import StaticStart, StaticStartError, detect_static_start

G = 9.80665
GYRO_BIAS = np.array([0.003, -0.002, 0.006])


def _detect(t: np.ndarray, gyro: np.ndarray, acc: np.ndarray) -> StaticStart:
    ss = load_ingest_config().static_start
    return detect_static_start(
        t,
        gyro,
        acc,
        window_s=ss.window_s,
        n_subwindows=ss.n_subwindows,
        eps_gyro_rad_s=ss.eps_gyro_rad_s,
        eps_acc_m_s2=ss.eps_acc_m_s2,
        max_norm_fraction=ss.max_norm_fraction,
        max_gap_s=ss.max_gap_s,
        fallback_duration_s=ss.fallback_duration_s,
        gravity_m_s2=ss.gravity_m_s2,
    )


# White noise per axis chosen so the eq:static-test statistics match the reference
# L2 at rest (gyro 0.012 rad/s, acc 0.020 m/s^2 with 0.1 s sub-windows). The real
# accelerometer's per-sample spread is larger (0.34) but averages out faster than white.
GYRO_NOISE = 0.035
ACC_NOISE = 0.058


def _imu(
    n: int,
    seed: int,
    acc_scale: float = 1.0,
    gyro_noise: float = GYRO_NOISE,
    acc_noise: float = ACC_NOISE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IMU at rest at 250 Hz with noise matching the reference L2 (see above)."""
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
    # The interval may run into the motion onset by part of a sub-window.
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
    # Moving (2 Hz, 0.5 rad/s) for 0.4 s, then still. Vibration well above 10 Hz would
    # average out within the 0.1 s sub-windows of eq:static-test and count as rest.
    gyro[:100] += 0.5 * np.sin(2 * np.pi * 2.0 * t[:100] * 1e-9)[:, None]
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


def test_slow_sway_rejected() -> None:
    """Slow motion buried in L2-sized per-sample noise is not static (sec:static-start).

    A 2 Hz sway of 0.1 rad/s amplitude with 0.1 m/s^2 of acceleration has a per-sample
    gyro spread of ~0.08 rad/s, which a per-sample test with eps set above the L2's
    0.03 rad/s noise would pass; its 0.1 s sub-window means differ by far more than noise.
    (A sway much slower than the window is indistinguishable from rest plus bias.)
    """
    t, gyro, acc = _imu(1000, 5)
    ts = t * 1e-9
    gyro += 0.1 * np.sin(2 * np.pi * 2.0 * ts)[:, None] * np.array([1.0, 0.3, 0.0])
    acc += 0.1 * np.sin(2 * np.pi * 2.0 * ts)[:, None] * np.array([0.0, 1.0, 0.0])
    ss = _detect(t, gyro, acc)
    assert not ss.found


def test_window_across_imu_gap_rejected() -> None:
    """Two 0.3 s rests either side of a 5.7 s gap are not a 0.5 s static interval."""
    rng = np.random.default_rng(6)
    t = np.r_[np.arange(75) * 4_000_000, 6_000_000_000 + np.arange(75) * 4_000_000]
    gyro = GYRO_BIAS + rng.normal(0, GYRO_NOISE, (150, 3))
    acc = np.array([0.0, 0.0, G]) + rng.normal(0, ACC_NOISE, (150, 3))
    ss = _detect(t.astype(np.int64), gyro, acc)
    assert not ss.found


def test_zero_acceleration_stream_rejected() -> None:
    """An all-zero accelerometer fails the static test and must not yield NaN biases."""
    n = 2500
    t = 1_797_000_000_000_000_000 + np.arange(n, dtype=np.int64) * 4_000_000
    gyro = np.zeros((n, 3))
    acc = np.zeros((n, 3))
    with pytest.raises(StaticStartError, match="no gravity direction"):
        _detect(t, gyro, acc)
