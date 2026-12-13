"""Static-start tests, spec sec:static-start."""

from __future__ import annotations

import numpy as np

from twinlidar.conventions import so3_exp
from twinlidar.ingest.static_start import StaticStart, detect_static_start


def _detect(t: np.ndarray, gyro: np.ndarray, acc: np.ndarray) -> StaticStart:
    return detect_static_start(
        t,
        gyro,
        acc,
        min_duration_s=0.5,
        max_gyro_norm_rad_s=0.02,
        max_acc_deviation_m_s2=0.2,
        fallback_duration_s=1.0,
        gravity_m_s2=9.80665,
    )


def _imu(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = (np.arange(n) * 4_000_000).astype(np.int64)
    tilt = so3_exp(np.array([0.1, -0.2, 0.0]))  # R_WB
    acc = (tilt.T @ np.array([0.0, 0.0, 9.80665])) + rng.normal(0, 0.03, (n, 3))
    gyro = np.array([0.003, -0.002, 0.001]) + rng.normal(0, 0.002, (n, 3))
    return t, gyro, acc


def test_static_start_found() -> None:
    t, gyro, acc = _imu(1000, 0)
    gyro[400:] += 0.5  # moves after 1.6 s
    ss = _detect(t, gyro, acc)
    assert ss.found
    assert ss.t_start_ns == 0
    np.testing.assert_allclose(ss.gyro_bias, [0.003, -0.002, 0.001], atol=5e-4)
    # R0 takes the measured specific force to +z: roll and pitch from gravity, zero yaw.
    up = ss.r0 @ ss.mean_acc
    np.testing.assert_allclose(up / np.linalg.norm(up), [0, 0, 1], atol=1e-12)


def test_static_start_later_in_recording() -> None:
    t, gyro, acc = _imu(1000, 1)
    gyro[:100] += 0.5  # moving for 0.4 s, then still
    ss = _detect(t, gyro, acc)
    assert ss.found
    assert ss.t_start_ns == t[100]


def test_fallback_when_never_still() -> None:
    t, gyro, acc = _imu(1000, 2)
    gyro += 0.3
    ss = _detect(t, gyro, acc)
    assert not ss.found
    assert ss.t_end_ns - ss.t_start_ns <= 1_000_000_000
