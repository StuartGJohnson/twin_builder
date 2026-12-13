"""Recording health from the ingested streams, spec sec:health.

The spec's live health check runs on the recorder. Ingest recomputes what a bag
allows: per-second point and IMU rates, the largest gap in each stream, and the
point-ordering statistics of sec:point-time. Packet-loss counters and the
dirty-cover percentage are not in the bag and are reported as unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Int64

from twinlidar.ingest.config import HealthConfig


@dataclass(frozen=True)
class StreamHealth:
    """Rate and gap statistics of one stream (host clock).

    Attributes:
        rate_hz: mean rate over the stream's span.
        min_second_rate_hz: lowest count in any complete 1 s bin.
        max_second_rate_hz: highest count in any complete 1 s bin.
        max_gap_s: largest interval between consecutive samples.
        rate_ok: every complete second reaches ``min_rate_fraction`` of nominal.
        gap_ok: no gap exceeds ``max_gap_s``.
    """

    rate_hz: float
    min_second_rate_hz: float
    max_second_rate_hz: float
    max_gap_s: float
    rate_ok: bool
    gap_ok: bool


def stream_health(
    t_ns: Int64[np.ndarray, " N"], nominal_hz: float, cfg: HealthConfig
) -> StreamHealth:
    """Per-second rate and gap statistics of sorted times (ns)."""
    if t_ns.shape[0] < 2:
        return StreamHealth(0.0, 0.0, 0.0, float("inf"), False, False)
    span = float(t_ns[-1] - t_ns[0]) * 1e-9
    sec = (t_ns - t_ns[0]) // 1_000_000_000
    counts = np.bincount(sec)
    full = counts[:-1] if counts.shape[0] > 1 else counts  # drop the partial last second
    gap = float(np.diff(t_ns).max()) * 1e-9
    return StreamHealth(
        rate_hz=(t_ns.shape[0] - 1) / span if span > 0 else 0.0,
        min_second_rate_hz=float(full.min()),
        max_second_rate_hz=float(full.max()),
        max_gap_s=gap,
        rate_ok=bool(full.min() >= cfg.min_rate_fraction * nominal_hz),
        gap_ok=gap <= cfg.max_gap_s,
    )


def imu_rate_stable(t_ns: Int64[np.ndarray, " N"], tolerance: float) -> bool:
    """Every complete second's IMU count is within ``tolerance`` of the median count."""
    sec = (t_ns - t_ns[0]) // 1_000_000_000
    counts = np.bincount(sec)
    full = counts[:-1] if counts.shape[0] > 1 else counts
    med = float(np.median(full))
    return bool(np.all(np.abs(full - med) <= tolerance * med))
