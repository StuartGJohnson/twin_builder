"""Stream health over the shared session interval, spec sec:health."""

from __future__ import annotations

import numpy as np

from twinlidar.ingest.config import load_ingest_config
from twinlidar.ingest.health import stream_health

T0 = 1_797_000_000_000_000_000


def _times(rate_hz: float, start_s: float, end_s: float) -> np.ndarray:
    n = round((end_s - start_s) * rate_hz)
    return T0 + np.rint((start_s + np.arange(n) / rate_hz) * 1e9).astype(np.int64)


def test_stream_stopping_early_fails_gap_check() -> None:
    """Points stop after 5 s while the IMU runs 20 s: a 15 s outage, not a healthy stream."""
    hc = load_ingest_config().health
    pts = _times(64_000.0, 0.0, 5.0)
    session = (T0, T0 + 20 * 10**9)
    own = stream_health(pts, hc.nominal_point_rate_hz, hc)
    shared = stream_health(pts, hc.nominal_point_rate_hz, hc, session)
    assert own.gap_ok  # judged on its own span the outage is invisible
    assert not shared.gap_ok
    assert abs(shared.end_early_s - 15.0) < 1e-3
    assert shared.rate_ok  # the samples it has arrive at the nominal rate


def test_stream_starting_late_fails_gap_check() -> None:
    hc = load_ingest_config().health
    imu = _times(250.0, 2.0, 20.0)
    h = stream_health(imu, hc.nominal_imu_rate_hz, hc, (T0, T0 + 20 * 10**9))
    assert not h.gap_ok
    assert abs(h.start_late_s - 2.0) < 1e-3


def test_start_skew_within_allowance_passes() -> None:
    """Streams start and stop a little apart (the reference bag: 49 ms and 21 ms): no flag."""
    hc = load_ingest_config().health
    imu = _times(250.0, 0.05, 19.98)
    h = stream_health(imu, hc.nominal_imu_rate_hz, hc, (T0, T0 + 20 * 10**9))
    assert h.gap_ok
    assert h.rate_ok


def test_subsecond_stream_rate_from_its_duration() -> None:
    """150 IMU samples 4 ms apart (0.6 s) run at 250 Hz, not "150 Hz"."""
    hc = load_ingest_config().health
    imu = _times(250.0, 0.0, 0.6)
    h = stream_health(imu, hc.nominal_imu_rate_hz, hc)
    assert abs(h.min_second_rate_hz - 250.0) < 1.0
    assert h.rate_ok
