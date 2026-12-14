"""Per-cloud point-time ordering check, spec sec:point-time (paragraph Ordering).

Within a packet of at most ``packet_size`` returns, consecutive ``time`` values
step by a whole multiple of the packet's increment (a multiple above one means
returns were dropped). At packet boundaries the step is irregular and may be
negative. The spec tolerates backward steps up to ``max_backward_s`` at packet
boundaries. Any other step (a larger backward step at a boundary, or a zero,
backward or irregular step inside a packet) is an ordering error: the affected
packet's returns are dropped and counted, and ingest continues.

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

A step is at a packet boundary when its run passes that test, and inside a
packet otherwise. The packets are the stretches between boundaries; a stretch
hiding a boundary is two or more packets and is dropped whole. An error at a
boundary (a backward step over ``max_backward_s``) drops the stretches on both
sides, since either may carry the wrong times. Without finite times or a
positive step no packet can be inferred, and the whole cloud is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64


@dataclass(frozen=True)
class CloudOrdering:
    """Ordering summary of one cloud (hardware time scale).

    Attributes:
        increment_s: median positive step between returns (s).
        n_backward: backward steps found at packet boundaries.
        max_backward_s: largest backward step size (s, positive), 0 if none.
        backward_sizes_s: every backward step size (s, positive), in cloud order.
        errors: human-readable violations; empty when the cloud is acceptable.
        keep: returns outside every packet with an ordering error, shape (N,).
    """

    increment_s: float
    n_backward: int
    max_backward_s: float
    backward_sizes_s: tuple[float, ...]
    errors: tuple[str, ...]
    keep: Bool[np.ndarray, " N"]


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
        The ordering summary; ``errors`` lists every violation and ``keep`` the
        returns that survive dropping the packets they affect.
    """
    t = np.asarray(time_s, dtype=np.float64)
    n = int(t.shape[0])
    drop_all = np.zeros(n, dtype=bool)
    bad = np.flatnonzero(~np.isfinite(t))
    if bad.shape[0]:
        msg = f"{bad.shape[0]} non-finite point times (first at return {bad[0]}): cloud dropped"
        return CloudOrdering(0.0, 0, 0.0, (), (msg,), drop_all)
    if n < 2:
        return CloudOrdering(0.0, 0, 0.0, (), (), np.ones(n, dtype=bool))
    d = np.diff(t)
    positive = d[d > 0.0]
    if positive.shape[0] == 0:
        return CloudOrdering(0.0, 0, 0.0, (), ("no positive time step: cloud dropped",), drop_all)
    inc = float(np.median(positive))
    q = d / inc
    regular = (np.abs(q - np.rint(q)) <= step_tolerance) & (np.rint(q) >= 1.0)
    cand = np.flatnonzero(~regular)  # step index j: between point j and j+1
    # Each candidate is judged against the last accepted boundary: an error step
    # inside a packet neither restarts the slot count nor shifts it (it counts as
    # one increment), so the packet's real boundary is still found. The loop runs
    # over candidates only, about one per packet.
    at_list: list[bool] = []
    len_list: list[int] = []
    start = 0
    t0 = float(t[0])  # time of slot 0 of the current stretch
    for j in cand.tolist():
        slot_j = round((float(t[j]) - t0) / inc)
        slots = slot_j + 1
        m = max(1, round(slots / packet_size))
        at = abs(slots - m * packet_size) <= boundary_slot_tolerance
        at_list.append(at)
        len_list.append(j + 1 - start)
        if at:
            start = j + 1
            t0 = float(t[j + 1])
        else:
            t0 = float(t[j + 1]) - (slot_j + 1) * inc
    at_boundary = np.array(at_list, dtype=bool)
    run_len = np.array(len_list, dtype=np.int64)  # returns since the last boundary

    backward = d[cand] < 0.0
    inside = ~at_boundary  # zero, backward or irregular positive: all errors inside a packet
    big = at_boundary & backward & (-d[cand] > max_backward_s)
    errors: list[str] = []
    for j, length in zip(cand[inside].tolist(), run_len[inside].tolist(), strict=True):
        kind = "backward step" if d[j] < 0 else "repeated time" if d[j] == 0 else "irregular step"
        errors.append(
            f"{kind} inside a packet ({d[j] * 1e6:+.1f} us after return {j}, "
            f"{length} returns since the previous boundary)"
        )
    for j in cand[big].tolist():
        errors.append(
            f"backward step of {-d[j] * 1e6:.1f} us at the boundary after return {j} "
            f"exceeds {max_backward_s * 1e6:.0f} us"
        )

    # Packets: stretches between boundary steps. Return i lies in stretch
    # #(boundary steps j < i); step j joins returns j and j + 1.
    bounds = cand[at_boundary]
    stretch: Int64[np.ndarray, " N"] = np.searchsorted(
        bounds, np.arange(n, dtype=np.int64), side="left"
    ).astype(np.int64)
    bad_stretch = np.zeros(bounds.shape[0] + 1, dtype=bool)
    bad_stretch[stretch[cand[inside]]] = True
    bad_stretch[stretch[cand[big]]] = True
    bad_stretch[stretch[cand[big] + 1]] = True
    keep = ~bad_stretch[stretch]

    nb = backward & at_boundary
    n_back = int(np.count_nonzero(nb))
    max_back = float(-d[cand[nb]].min()) if n_back else 0.0
    sizes = tuple(float(x) for x in (-d[cand[nb]]).tolist())
    return CloudOrdering(inc, n_back, max_back, sizes, tuple(errors), keep)
