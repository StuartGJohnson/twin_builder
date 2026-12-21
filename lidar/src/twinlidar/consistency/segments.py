"""Segments: cuts, anchor poses and rigid local clouds (sec:segments).

The session is cut into segments of nominal length 2 s (1-3 s), preferring cuts at
suspect initialiser windows (sec:window-quality). Each segment's returns are placed
with the initial spline and expressed in the frame of its anchor pose
T_WS = T_WB(tau_S) at the segment midpoint; only the anchors are estimated later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64

from twinlidar.consistency.config import SegmentsConfig
from twinlidar.conventions import se3_from_rt, se3_inverse
from twinlidar.init.odometry import SessionData
from twinlidar.trajectory.spline import Spline, evaluate


@dataclass(frozen=True)
class Cuts:
    """Segment spans [t0, t1) (ns) and whether each segment's start/end cut is suspect.

    Attributes:
        t0_ns, t1_ns: span of segment j, shape (J,); t1 of j equals t0 of j + 1.
        suspect_cut: whether the cut *after* segment j is at a suspect window,
            shape (J,); the last entry is False.
    """

    t0_ns: Int64[np.ndarray, " J"]
    t1_ns: Int64[np.ndarray, " J"]
    suspect_cut: Bool[np.ndarray, " J"]

    @property
    def n(self) -> int:
        return int(self.t0_ns.shape[0])

    def untrusted(self) -> Bool[np.ndarray, " J"]:
        """Segment j is adjacent to a suspect cut (its initial pose is untrusted)."""
        before = np.r_[False, self.suspect_cut[:-1]]
        return self.suspect_cut | before


def cut_session(
    t_start_ns: int,
    t_end_ns: int,
    suspect_ns: Int64[np.ndarray, " S"],
    cfg: SegmentsConfig,
) -> Cuts:
    """Cut [t_start, t_end) into segments (sec:hypotheses, Implementation details).

    Greedy: walking forward from the last cut while more than ``max_s`` remains, cut at
    the first suspect time within [min_s, max_s] of it, or at the nominal length if there
    is none. [I] No cut leaves less than ``min_s`` before the end, so the last segment
    also lies within [min_s, max_s] (a session shorter than ``min_s`` is one segment).

    Args:
        t_start_ns, t_end_ns: session span (ns).
        suspect_ns: times of suspect windows (ns), e.g. midpoints of their new intervals.
        cfg: segment lengths.
    """
    if t_end_ns <= t_start_ns:
        raise ValueError("empty session span")
    nom = round(cfg.length_s * 1e9)
    lo = round(cfg.min_s * 1e9)
    hi = round(cfg.max_s * 1e9)
    sus = np.sort(np.asarray(suspect_ns, dtype=np.int64))
    cuts: list[int] = [t_start_ns]
    flags: list[bool] = []
    s = t_start_ns
    while t_end_ns - s > hi:
        cand = sus[(sus >= s + lo) & (sus <= s + hi) & (sus <= t_end_ns - lo)]
        if cand.shape[0]:
            c = int(cand[0])  # sorted: the first suspect
            flags.append(True)
        else:
            c = min(s + nom, t_end_ns - lo)
            flags.append(False)
        cuts.append(c)
        s = c
    cuts.append(t_end_ns)
    flags.append(False)
    t0 = np.array(cuts[:-1], dtype=np.int64)
    t1 = np.array(cuts[1:], dtype=np.int64)
    return Cuts(t0, t1, np.array(flags, dtype=bool))


@dataclass(frozen=True)
class Segment:
    """One segment's rigid local cloud in its anchor frame S (sec:segments).

    Attributes:
        index: segment index j.
        t0_ns, t1_ns: span [t0, t1) (ns).
        anchor_ns: anchor time tau_S (midpoint, ns).
        t_ws: initial anchor pose T_WS^(0), shape (4, 4).
        t_ns: return times (ns), shape (N,).
        x_s: returns (m, frame S), shape (N, 3).
        o_s: ray origins (lidar position, m, frame S), shape (N, 3).
    """

    index: int
    t0_ns: int
    t1_ns: int
    anchor_ns: int
    t_ws: Float64[np.ndarray, "4 4"]
    t_ns: Int64[np.ndarray, " N"]
    x_s: Float32[np.ndarray, "N 3"]
    o_s: Float32[np.ndarray, "N 3"]

    @property
    def n_points(self) -> int:
        return int(self.t_ns.shape[0])


def anchor_poses(
    spline: Spline, cuts: Cuts
) -> tuple[Int64[np.ndarray, " J"], Float64[np.ndarray, "J 4 4"]]:
    """Anchor times (midpoints, ns) and initial anchor poses T_WS^(0) = T_WB(tau_S)."""
    tau = (cuts.t0_ns + cuts.t1_ns) // 2
    st = evaluate(spline, tau)
    return tau, se3_from_rt(st.r, st.p)


def build_segments(
    data: SessionData, spline: Spline, cuts: Cuts, batch: int = 500_000
) -> list[Segment]:
    """Each segment's usable returns and ray origins in its anchor frame (sec:segments).

    Returns outside the spline's interval are dropped. Positions use
    T_WB(t) T_BL x_L from the initial spline; ray origins are the lidar position
    T_WB(t) T_BL 0 (sec:geometry).
    """
    tau, t_ws = anchor_poses(spline, cuts)
    inv = se3_inverse(t_ws)
    keep = data.usable & (data.t_ns >= spline.t_start_ns) & (data.t_ns < spline.t_end_ns)
    out: list[Segment] = []
    r_bl, p_bl = data.t_bl[:3, :3], data.t_bl[:3, 3]
    for j in range(cuts.n):
        a = int(np.searchsorted(data.t_ns, int(cuts.t0_ns[j]), side="left"))
        b = int(np.searchsorted(data.t_ns, int(cuts.t1_ns[j]), side="left"))
        idx = a + np.flatnonzero(keep[a:b])
        xs = np.empty((idx.shape[0], 3), dtype=np.float32)
        os_ = np.empty((idx.shape[0], 3), dtype=np.float32)
        r_sw, p_sw = inv[j, :3, :3], inv[j, :3, 3]
        for c0 in range(0, idx.shape[0], batch):
            sl = idx[c0 : c0 + batch]
            st = evaluate(spline, data.t_ns[sl])
            x_b = data.x_l[sl].astype(np.float64) @ r_bl.T + p_bl
            x_w = np.einsum("nij,nj->ni", st.r, x_b) + st.p
            o_w = st.r @ p_bl + st.p
            xs[c0 : c0 + sl.shape[0]] = x_w @ r_sw.T + p_sw
            os_[c0 : c0 + sl.shape[0]] = o_w @ r_sw.T + p_sw
        out.append(
            Segment(
                j,
                int(cuts.t0_ns[j]),
                int(cuts.t1_ns[j]),
                int(tau[j]),
                t_ws[j],
                data.t_ns[idx],
                xs,
                os_,
            )
        )
    return out


def relative_motion(
    spline: Spline, t_ws: Float64[np.ndarray, "4 4"], t_ns: np.ndarray
) -> np.ndarray:
    """T_SB(tau) = T_WS^(0)^-1 T_WB^(0)(tau), held fixed within the segment (sec:segments).

    Returns shape (M, 4, 4).
    """
    st = evaluate(spline, np.asarray(t_ns, dtype=np.int64))
    return se3_inverse(t_ws) @ se3_from_rt(st.r, st.p)
