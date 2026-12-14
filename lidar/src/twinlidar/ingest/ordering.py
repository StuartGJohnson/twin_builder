"""Per-cloud point-time ordering check, spec sec:point-time (paragraph Ordering).

Within a packet of at most ``packet_size`` returns, consecutive ``time`` values
step by a whole multiple of the packet's increment (a multiple above one means
returns were dropped). At packet boundaries the step is irregular and may be
negative. The spec tolerates backward steps up to ``max_backward_s`` at packet
boundaries and rejects larger ones, or any backward step inside a packet.

Packet boundaries are not marked in the cloud, so they are inferred:

* a step is *regular* when it is a whole multiple (>= 1) of the cloud's median
  positive step, within ``step_tolerance`` of that increment; every other step is
  a boundary candidate;
* the run since the previous candidate (or the cloud start) spans S time slots,
  S = round((t_j - t_start) / increment) + 1: a dropped return still uses its
  slot, so S counts packet positions, not returns. A boundary ends a whole
  number m >= 1 of packets (m > 1 when a boundary step happens to look
  regular): with m = max(1, round(S / packet_size)), the step is at a boundary
  when |S - m packet_size| <= boundary_slot_tolerance. The window is the same
  for every m, so a run hiding boundaries does not loosen it. (Reference bag:
  2110 irregular steps, 186 runs hiding one or two boundaries, every boundary
  within -35..+14 slots.)

A backward step is at a packet boundary when its run length passes that test,
and inside a packet otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float32, Float64


class OrderingError(RuntimeError):
    """Point times violate the ordering rules of sec:point-time."""


@dataclass(frozen=True)
class CloudOrdering:
    """Ordering summary of one cloud (hardware time scale).

    Attributes:
        increment_s: median positive step between returns (s).
        n_backward: backward steps found at packet boundaries.
        max_backward_s: largest backward step size (s, positive), 0 if none.
        backward_sizes_s: every backward step size (s, positive), in cloud order.
        errors: human-readable violations; empty when the cloud is acceptable.
    """

    increment_s: float
    n_backward: int
    max_backward_s: float
    backward_sizes_s: tuple[float, ...]
    errors: tuple[str, ...]


def check_cloud_ordering(
    time_s: Float32[np.ndarray, " N"] | Float64[np.ndarray, " N"],
    *,
    max_backward_s: float,
    packet_size: int,
    boundary_slot_tolerance: int,
    step_tolerance: float,
) -> CloudOrdering:
    """Check one cloud's per-point ``time`` field (s, hardware scale, relative to its stamp).

    Args:
        time_s: the PointCloud2 ``time`` field in message order, shape (N,).
        max_backward_s: largest tolerated backward step at a packet boundary (s).
        packet_size: returns per packet (300 for the L2).
        boundary_slot_tolerance: slots by which a run ending at a packet boundary
            may differ from a whole number of packets.
        step_tolerance: allowed deviation of a regular step from a whole number of
            increments, as a fraction of the increment.

    Returns:
        The ordering summary; ``errors`` lists every violation.
    """
    t = np.asarray(time_s, dtype=np.float64)
    bad = np.flatnonzero(~np.isfinite(t))
    if bad.shape[0]:
        return CloudOrdering(
            0.0, 0, 0.0, (), (f"{bad.shape[0]} non-finite point times (first at return {bad[0]})",)
        )
    if t.shape[0] < 2:
        return CloudOrdering(0.0, 0, 0.0, (), ())
    d = np.diff(t)
    positive = d[d > 0.0]
    if positive.shape[0] == 0:
        return CloudOrdering(0.0, 0, 0.0, (), ("no positive time step in cloud",))
    inc = float(np.median(positive))
    q = d / inc
    regular = (np.abs(q - np.rint(q)) <= step_tolerance) & (np.rint(q) >= 1.0)
    cand = np.flatnonzero(~regular)  # step index j: between point j and j+1
    run_start = np.r_[0, cand[:-1] + 1]
    run_len = cand + 1 - run_start  # returns from the previous boundary to point j
    slots = np.rint((t[cand] - t[run_start]) / inc).astype(np.int64) + 1
    m = np.maximum(1, np.rint(slots / packet_size)).astype(np.int64)
    at_boundary = np.abs(slots - m * packet_size) <= boundary_slot_tolerance

    backward = d[cand] < 0.0
    errors: list[str] = []
    for j, length in zip(
        cand[backward & ~at_boundary].tolist(),
        run_len[backward & ~at_boundary].tolist(),
        strict=True,
    ):
        errors.append(
            f"backward step of {-d[j] * 1e6:.1f} us inside a packet "
            f"(after return {j}, {length} returns since the previous boundary)"
        )
    # sec:point-time, Ordering: within a packet times strictly increase, so a zero
    # step is an error there; at a boundary it is a tolerated (zero) overlap.
    zero = (d[cand] == 0.0) & ~at_boundary
    for j, length in zip(cand[zero].tolist(), run_len[zero].tolist(), strict=True):
        errors.append(
            f"repeated time inside a packet (after return {j}, {length} returns since "
            "the previous boundary)"
        )
    big = backward & (-d[cand] > max_backward_s)
    for j in cand[big].tolist():
        errors.append(
            f"backward step of {-d[j] * 1e6:.1f} us at return {j} exceeds "
            f"{max_backward_s * 1e6:.0f} us"
        )
    n_back = int(np.count_nonzero(backward))
    max_back = float(-d[cand[backward]].min()) if n_back else 0.0
    sizes = tuple(float(x) for x in (-d[cand[backward]]).tolist())
    return CloudOrdering(inc, n_back, max_back, sizes, tuple(errors))
