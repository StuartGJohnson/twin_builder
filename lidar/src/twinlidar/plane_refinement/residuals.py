"""Placement of returns and point-to-plane normal equations (sec:evm-cost to sec:grouping).

With planes frozen, the residuals of eq:p2plane that share a knot interval touch the same
keys: the four knots, and E and D when those are free. Their linearisation is accumulated
as one quadratic form per interval; per-return Jacobians are not kept (sec:grouping).
The NumPy functions here are the reference for the C++ ports in ``_core``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64

from twinlidar import _libs
from twinlidar.plane_refinement.voxels import Rays
from twinlidar.trajectory.residuals import plane_residual, world_point
from twinlidar.trajectory.spline import Spline, evaluate, segment

KNOT_COLUMNS: int = 24  # four knots, [phi; rho] each
ALL_COLUMNS: int = 31  # ... then E (6) and D (1), sec:grouping


@dataclass(frozen=True)
class PlaneTerms:
    """The frozen point-to-plane residuals of one inner solve (eq:p2plane).

    Attributes:
        t_ns: return times on the lidar clock (ns), sorted, shape (N,).
        x_l: returns (m, L), shape (N, 3).
        normal: n_v of each return's leaf (W), shape (N, 3).
        centre: x_bar_v of each return's leaf (m, W), shape (N, 3).
        sqrt_w: sqrt(w_i omega_v) (1/m), omega_v the frozen Huber weight, shape (N,).
    """

    t_ns: Int64[np.ndarray, " N"]
    x_l: Float64[np.ndarray, "N 3"]
    normal: Float64[np.ndarray, "N 3"]
    centre: Float64[np.ndarray, "N 3"]
    sqrt_w: Float64[np.ndarray, " N"]

    @property
    def n(self) -> int:
        return int(self.t_ns.shape[0])


def place_returns_numpy(
    spline: Spline,
    t_ns: Int64[np.ndarray, " N"],
    x_l: Float32[np.ndarray, "N 3"] | Float64[np.ndarray, "N 3"],
    t_bl: Float64[np.ndarray, "4 4"],
    delta_lb_s: float,
    batch: int = 200_000,
) -> Rays:
    """NumPy reference of :func:`place_returns`."""
    n = int(t_ns.shape[0])
    x_w, o_w = np.empty((n, 3)), np.empty((n, 3))
    for a in range(0, n, batch):
        sl = slice(a, a + batch)
        st = evaluate(spline, t_ns[sl], delta_lb_s)
        q = np.asarray(x_l[sl], dtype=np.float64) @ t_bl[:3, :3].T + t_bl[:3, 3]
        x_w[sl] = np.einsum("nij,nj->ni", st.r, q) + st.p
        o_w[sl] = st.r @ t_bl[:3, 3] + st.p
    d = x_w - o_w
    r = np.linalg.norm(d, axis=1)
    return Rays(x_w, o_w, d / np.maximum(r, 1e-9)[:, None], r)


def place_returns(
    spline: Spline,
    t_ns: Int64[np.ndarray, " N"],
    x_l: Float32[np.ndarray, "N 3"] | Float64[np.ndarray, "N 3"],
    t_bl: Float64[np.ndarray, "4 4"],
    delta_lb_s: float,
) -> Rays:
    """Returns and rays in W, eq:point-world-spline, each at its own time t + delta_LB.

    The ray origin is the lidar frame's origin (sec:geometry with zero axis offsets, as in
    the earlier stages).

    Args:
        spline: pose knots of T_WB.
        t_ns: return times on the lidar clock (ns), shape (N,).
        x_l: returns (m, L), shape (N, 3).
        t_bl: extrinsic T_BL.
        delta_lb_s: clock offset delta_LB (s).

    Raises:
        ValueError: a time outside the spline's interval.
    """
    core = _libs.core()
    if core is None:
        return place_returns_numpy(spline, t_ns, x_l, t_bl, delta_lb_s)
    x, o, u, r = core.place_returns(
        spline.t0_ns,
        spline.dt_ns,
        spline.r,
        spline.p,
        t_ns,
        np.asarray(x_l, dtype=np.float64),
        t_bl,
        delta_lb_s,
    )
    return Rays(x, o, u, r)


def plane_blocks_numpy(
    spline: Spline,
    terms: PlaneTerms,
    t_bl: Float64[np.ndarray, "4 4"],
    delta_lb_s: float,
    calibrate: bool,
    batch: int = 100_000,
) -> Float64[np.ndarray, "K C1 C1"]:
    """NumPy reference of :func:`plane_blocks`."""
    c = ALL_COLUMNS if calibrate else KNOT_COLUMNS
    out = np.zeros((spline.n_knots, c + 1, c + 1))
    for a in range(0, terms.n, batch):
        sl = slice(a, a + batch)
        t, x_l = terms.t_ns[sl], terms.x_l[sl]
        g = terms.normal[sl] * terms.sqrt_w[sl, None]
        k, _ = segment(spline, t, delta_lb_s)
        jr = np.empty((t.shape[0], c + 1))
        if calibrate:
            wp = world_point(spline, t, x_l, t_bl, delta_lb_s)
            jr[:, :24] = np.einsum("ni,nkij->nkj", g, wp.d_knots).reshape(-1, 24)
            jr[:, 24:30] = np.einsum("ni,nij->nj", g, wp.d_extrinsic)
            jr[:, 30] = np.einsum("ni,ni->n", g, wp.d_offset[:, :, 0])
            jr[:, c] = np.einsum("ni,ni->n", g, wp.x - terms.centre[sl])
        else:
            # A constant offset shifts the times; whole nanoseconds are exact enough here.
            pr = plane_residual(
                spline,
                t + round(delta_lb_s * 1e9),
                x_l,
                t_bl,
                terms.normal[sl],
                terms.centre[sl],
                terms.sqrt_w[sl],
            )
            jr[:, :24] = pr.d_knots.reshape(-1, 24)
            jr[:, c] = pr.e
        order = np.argsort(k, kind="stable")
        ks, start = np.unique(k[order], return_index=True)
        for m, rows in zip(ks.tolist(), np.split(order, start[1:]), strict=True):
            out[m] += jr[rows].T @ jr[rows]
    return out


def plane_blocks(
    spline: Spline,
    terms: PlaneTerms,
    t_bl: Float64[np.ndarray, "4 4"],
    delta_lb_s: float,
    calibrate: bool,
) -> Float64[np.ndarray, "K C1 C1"]:
    """SplinePointPlaneFactor quadratic forms, summed per knot interval (sec:grouping).

    Block k is [J r]^T [J r] over the residuals of eq:p2plane whose time t + delta_LB lies
    in knot interval k: J^T J in the leading C x C part, J^T r in the last column and
    r^T r in the last entry. Columns are right perturbations [phi; rho] of knots
    k-1 .. k+2, then (``calibrate``) of E = T_BL (6) and D = delta_LB (1, per second).
    The interval is found at the current delta_LB, so returns move between blocks as D
    changes. Blocks of intervals without returns are zero.

    Args:
        spline: pose knots of T_WB (K knots).
        terms: frozen planes, returns and weights.
        t_bl: extrinsic T_BL.
        delta_lb_s: clock offset delta_LB (s).
        calibrate: include the E and D columns (C = 31, else C = 24).
    """
    core = _libs.core()
    if core is None:
        return plane_blocks_numpy(spline, terms, t_bl, delta_lb_s, calibrate)
    out: Float64[np.ndarray, "K C1 C1"] = core.plane_blocks(
        spline.t0_ns,
        spline.dt_ns,
        spline.r,
        spline.p,
        terms.t_ns,
        terms.x_l,
        terms.normal,
        terms.centre,
        terms.sqrt_w,
        t_bl,
        delta_lb_s,
        calibrate,
    )
    return out


def limit_groups(
    leaf: Int64[np.ndarray, " N"],
    interval: Int64[np.ndarray, " N"],
    candidate: Bool[np.ndarray, " N"],
    priority: Int64[np.ndarray, " N"],
    n_max: int,
) -> Int64[np.ndarray, " S"]:
    """At most ``n_max`` returns per (leaf, knot interval) group (sec:grouping).

    Each group keeps its returns of lowest ``priority``. With ``priority`` a random
    permutation this is a uniform draw; reusing the same permutation at every refit keeps
    the draw stable where the groups do not change, so that the knot updates that stop the
    outer rounds measure convergence and not resampling noise.

    Returns:
        Sorted indices of the kept returns.
    """
    idx = np.flatnonzero(candidate)
    if idx.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    order = idx[np.argsort(priority[idx])]
    key = leaf[order] * (int(interval.max()) + 1) + interval[order]
    by_group = np.argsort(key, kind="stable")
    ks = key[by_group]
    new: Bool[np.ndarray, " G"] = np.r_[True, ks[1:] != ks[:-1]]
    at = np.arange(ks.shape[0], dtype=np.int64)
    start: Int64[np.ndarray, " G"] = np.where(new, at, 0).astype(np.int64)
    rank = at - np.maximum.accumulate(start)
    return np.sort(order[by_group[rank < n_max]]).astype(np.int64)
