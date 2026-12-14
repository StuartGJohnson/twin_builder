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
        start_late_s: how long after the session start the stream begins.
        end_early_s: how long before the session end the stream stops.
        rate_ok: every complete second reaches ``min_rate_fraction`` of nominal.
        gap_ok: no gap exceeds ``max_gap_s``, and the stream neither starts late
            nor stops early by more than ``edge_allowance_s``.
    """

    rate_hz: float
    min_second_rate_hz: float
    max_second_rate_hz: float
    max_gap_s: float
    start_late_s: float
    end_early_s: float
    rate_ok: bool
    gap_ok: bool


def stream_health(
    t_ns: Int64[np.ndarray, " N"],
    nominal_hz: float,
    cfg: HealthConfig,
    session_ns: tuple[int, int] | None = None,
) -> StreamHealth:
    """Per-second rate and gap statistics of sorted times (ns).

    Args:
        t_ns: sample times (ns, host clock), sorted, shape (N,).
        nominal_hz: the stream's nominal rate.
        session_ns: (start, end) of the session over all streams (ns). A stream
            that starts late or stops early leaves an outage the inter-sample gaps
            do not see; beyond ``edge_allowance_s`` it fails the gap check.
            None: the stream's own span.
    """
    if t_ns.shape[0] < 2:
        return StreamHealth(0.0, 0.0, 0.0, float("inf"), 0.0, 0.0, False, False)
    t0, t1 = session_ns if session_ns is not None else (int(t_ns[0]), int(t_ns[-1]))
    start_late = max(0.0, float(int(t_ns[0]) - t0) * 1e-9)
    end_early = max(0.0, float(t1 - int(t_ns[-1])) * 1e-9)
    span = float(t_ns[-1] - t_ns[0]) * 1e-9
    sec = (t_ns - t_ns[0]) // 1_000_000_000
    counts = np.bincount(sec)
    rate = (t_ns.shape[0] - 1) / span if span > 0 else 0.0
    # Drop the partial last second. Shorter than a second there is no complete bin,
    # and the partial count is not a rate in Hz: use the observed rate.
    full = counts[:-1].astype(np.float64) if counts.shape[0] > 1 else np.array([rate])
    gap = float(np.diff(t_ns).max()) * 1e-9
    return StreamHealth(
        rate_hz=rate,
        min_second_rate_hz=float(full.min()),
        max_second_rate_hz=float(full.max()),
        max_gap_s=gap,
        start_late_s=start_late,
        end_early_s=end_early,
        rate_ok=bool(full.min() >= cfg.min_rate_fraction * nominal_hz),
        gap_ok=gap <= cfg.max_gap_s and max(start_late, end_early) <= cfg.edge_allowance_s,
    )


def imu_rate_stable(t_ns: Int64[np.ndarray, " N"], tolerance: float) -> bool:
    """Every complete second's IMU count is within ``tolerance`` of the median count."""
    sec = (t_ns - t_ns[0]) // 1_000_000_000
    counts = np.bincount(sec)
    full = counts[:-1] if counts.shape[0] > 1 else counts
    med = float(np.median(full))
    return bool(np.all(np.abs(full - med) <= tolerance * med))
