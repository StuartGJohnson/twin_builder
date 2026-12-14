"""Sensor-fixed return mask at ingest, spec sec:body-mask.

Implements eq:body-rot, eq:body-score and eq:body-test.

A voxel of the lidar frame L that keeps being hit across windows separated by a
large rotation, and that rays never pass through, is sensor-fixed.

Implementation choices the spec leaves open (stated here, reported to the owner):

* Rays for the pass-through test start at the L origin. Each ray is sampled every
  s_b/2 from s_b/2 up to min(r - s_b, r_b); a straight ray enters a convex voxel
  once, so consecutive equal samples are the only duplicates.
* Window rotations use the IMU sample nearest each window midpoint.
* A chunk "has too little rotation" when fewer than ``inherit_fraction`` of its
  hit voxels reach P_min informative pairs.
* Each point takes the mask of the chunk whose centre is nearest its time.
* Line-like and surface-like fits use the eigenvectors of the same 3x3x3
  neighbourhood PCA that decides h_{v,k}; the hit threshold n_min = 3 is below
  the 5 returns a fit needs, so some hit voxels have no fit (|Delta| is used).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int8, Int32, Int64

from twinlidar import _libs
from twinlidar.conventions import so3_cumulative_product, so3_exp
from twinlidar.ingest.config import BodyMaskConfig

FIT_NONE = 0
FIT_SURFACE = 1
FIT_LINE = 2


@dataclass(frozen=True)
class VoxelGrid:
    """Dense voxel grid in L over the ball |x| <= radius and the rig boxes (sec:body-mask, Grid).

    The automatic mask stays within the ball (``in_ball``); the grid extends past it
    only so that the fixed rig mask M_0 can reach boxes outside the ball.

    Index i along an axis covers [(i - half) s, (i - half + 1) s).
    """

    voxel_m: float
    radius_m: float
    half: int

    @property
    def size(self) -> int:
        return 2 * self.half

    @property
    def count(self) -> int:
        return self.size**3

    @staticmethod
    def make(
        voxel_m: float,
        radius_m: float,
        rig_boxes: tuple[tuple[float, float, float, float, float, float], ...] = (),
    ) -> VoxelGrid:
        """Grid of voxel size ``voxel_m`` (m) reaching ``radius_m`` and every rig box (m, L)."""
        extent = max([radius_m, *(abs(c) for b in rig_boxes for c in b)])
        return VoxelGrid(voxel_m, radius_m, int(np.ceil(extent / voxel_m)))

    def index(
        self, xyz: Float32[np.ndarray, "N 3"] | Float64[np.ndarray, "N 3"]
    ) -> Int64[np.ndarray, " N"]:
        """Flat voxel index of each point (m, frame L); -1 outside the grid."""
        ijk = np.floor(np.asarray(xyz, dtype=np.float64) / self.voxel_m).astype(np.int64)
        ijk += self.half
        inside = np.all((ijk >= 0) & (ijk < self.size), axis=-1)
        flat = (ijk[..., 0] * self.size + ijk[..., 1]) * self.size + ijk[..., 2]
        return np.where(inside, flat, -1)

    def centres(self, flat: Int64[np.ndarray, " V"]) -> Float64[np.ndarray, "V 3"]:
        """Voxel centres (m, frame L) of flat indices."""
        g = self.size
        i, rem = np.divmod(flat, g * g)
        j, k = np.divmod(rem, g)
        return (np.stack([i, j, k], axis=-1) - self.half + 0.5) * self.voxel_m

    def in_ball(self) -> Bool[np.ndarray, " G3"]:
        """Mask of voxels whose centre lies within the radius."""
        c = self.centres(np.arange(self.count, dtype=np.int64))
        return np.linalg.norm(c, axis=1) <= self.radius_m


@dataclass(frozen=True)
class BodyMask:
    """Ingest body mask (artefact ``ingest/body_mask.npz``).

    Attributes:
        chunk_t0_ns: chunk start times (ns, host clock), shape (C,).
        chunk_t1_ns: chunk end times (ns), shape (C,).
        chunk_inherited: chunk had too little rotation and inherited the mask, shape (C,).
        chunk_offsets: start of each chunk's voxels in ``voxels``, shape (C + 1,).
        voxels: flat voxel indices of every chunk mask M_c, concatenated.
        point_flag: per-point sensor-fixed label, shape (N,).
        grid: the voxel grid the indices refer to.
    """

    chunk_t0_ns: Int64[np.ndarray, " C"]
    chunk_t1_ns: Int64[np.ndarray, " C"]
    chunk_inherited: Bool[np.ndarray, " C"]
    chunk_offsets: Int64[np.ndarray, " C1"]
    voxels: Int32[np.ndarray, " V"]
    point_flag: Bool[np.ndarray, " N"]
    grid: VoxelGrid


def gyro_rotations(
    imu_t_ns: Int64[np.ndarray, " M"],
    gyro: Float64[np.ndarray, "M 3"],
    gyro_bias: Float64[np.ndarray, "3"],
) -> Float64[np.ndarray, "M 3 3"]:
    """Body orientation at each IMU sample relative to the first, eq:body-rot.

    R(t_0) = I and R(t_{j+1}) = R(t_j) Exp((omega_j - b_g) dt_j).

    Args:
        imu_t_ns: IMU times (ns), sorted, shape (M,).
        gyro: angular velocity (rad/s, frame B), shape (M, 3).
        gyro_bias: b_g (rad/s), shape (3,).

    Returns:
        Rotations R_{B_0 B_j}, shape (M, 3, 3).
    """
    dt = np.diff(imu_t_ns).astype(np.float64) * 1e-9
    inc = so3_exp((gyro[:-1] - gyro_bias) * dt[:, None])
    out = np.empty((imu_t_ns.shape[0], 3, 3), dtype=np.float64)
    out[0] = np.eye(3)
    if inc.shape[0]:
        out[1:] = so3_cumulative_product(inc)
    return out


def nearest_sample(
    t_ns: Int64[np.ndarray, " M"], q_ns: Int64[np.ndarray, " Q"]
) -> Int64[np.ndarray, " Q"]:
    """Index of the sample nearest in time to each query (ties to the earlier sample).

    Args:
        t_ns: sample times (ns), sorted, shape (M,), M >= 1.
        q_ns: query times (ns), shape (Q,).
    """
    m = t_ns.shape[0]
    hi = np.clip(np.searchsorted(t_ns, q_ns), 0, m - 1)
    lo = np.clip(hi - 1, 0, m - 1)
    take_lo = np.abs(q_ns - t_ns[lo]) <= np.abs(t_ns[hi] - q_ns)
    out: Int64[np.ndarray, " Q"] = np.where(take_lo, lo, hi).astype(np.int64)
    return out


@dataclass(frozen=True)
class WindowHits:
    """Hit voxels of one window and the PCA fit of the local structure (sec:body-mask).

    Attributes:
        voxels: hit voxel indices (h_{v,k} = 1), sorted, shape (H,).
        kind: FIT_NONE (< min_fit_points returns), FIT_SURFACE or FIT_LINE, shape (H,).
        axis: surface normal e_0 or line direction e_2 (unit, frame L), shape (H, 3).
        sigma: its angular uncertainty (rad): sigma_n = max(sqrt(l0/l1), s_min) for
            surfaces, sigma_e = max(sqrt(l1/l2), s_min) for lines, shape (H,).
        centre: centroid mu of the fitted returns (m, frame L), shape (H, 3).
    """

    voxels: Int64[np.ndarray, " H"]
    kind: Int8[np.ndarray, " H"]
    axis: Float64[np.ndarray, "H 3"]
    sigma: Float64[np.ndarray, " H"]
    centre: Float64[np.ndarray, "H 3"]


def _neighbourhood_sum(
    grid: VoxelGrid, x: Float64[np.ndarray, " G3"]
) -> Float64[np.ndarray, " G3"]:
    """Sum of a per-voxel quantity over each voxel and its 26 neighbours."""
    g = grid.size
    return np.asarray(
        _libs.ndimage().convolve(
            x.reshape(g, g, g), np.ones((3, 3, 3), dtype=np.float64), mode="constant"
        ),
        dtype=np.float64,
    ).ravel()


def _window_hits(
    grid: VoxelGrid,
    flat: Int64[np.ndarray, " N"],
    xyz: Float32[np.ndarray, "N 3"],
    min_hits: int,
    ball: Bool[np.ndarray, " G3"],
    min_fit_points: int,
    line_ratio: float,
    sigma_min: float,
) -> WindowHits:
    """Hits h_{v,k}: >= min_hits returns in v or its 26 neighbours; plus their PCA fit.

    The same returns are fitted (sec:body-mask, local structure): line-like when
    lambda_1 < line_ratio * lambda_2, surface-like otherwise (no planarity gate),
    no fit below ``min_fit_points`` returns.
    """
    sel = flat >= 0
    f = flat[sel]
    p = np.asarray(xyz[sel], dtype=np.float64)
    m = grid.count
    stats = [np.bincount(f, minlength=m).astype(np.float64)]
    stats += [np.bincount(f, weights=p[:, i], minlength=m) for i in range(3)]
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    stats += [np.bincount(f, weights=p[:, i] * p[:, j], minlength=m) for i, j in pairs]
    summed = [_neighbourhood_sum(grid, x) for x in stats]
    hit = np.flatnonzero((summed[0] >= min_hits) & ball).astype(np.int64)
    n = summed[0][hit]
    mean = np.stack([summed[1 + i][hit] for i in range(3)], axis=1) / n[:, None]
    cov = np.empty((hit.shape[0], 3, 3), dtype=np.float64)
    for k, (i, j) in enumerate(pairs):
        c = summed[4 + k][hit] / n - mean[:, i] * mean[:, j]
        cov[:, i, j] = c
        cov[:, j, i] = c
    if hit.shape[0] == 0:
        return WindowHits(
            hit,
            np.zeros(0, np.int8),
            np.zeros((0, 3), np.float64),
            np.zeros(0, np.float64),
            np.zeros((0, 3), np.float64),
        )
    evals, evecs = np.linalg.eigh(cov)  # ascending: lambda_0 <= lambda_1 <= lambda_2
    lam = np.maximum(evals, 0.0)
    line = lam[:, 1] < line_ratio * lam[:, 2]
    kind = np.where(line, FIT_LINE, FIT_SURFACE).astype(np.int8)
    kind[n < min_fit_points] = FIT_NONE
    axis = np.where(line[:, None], evecs[:, :, 2], evecs[:, :, 0])
    num = np.where(line, lam[:, 1], lam[:, 0])
    den = np.maximum(np.where(line, lam[:, 2], lam[:, 1]), 1e-30)
    sigma = np.maximum(np.sqrt(num / den), sigma_min)  # eq:body-normal-safe, eq:body-line-safe
    return WindowHits(hit, kind, axis, sigma, mean)


def _window_free(
    grid: VoxelGrid, xyz: Float32[np.ndarray, "N 3"], min_hits: int
) -> Int64[np.ndarray, " F"]:
    """Voxels crossed by >= min_hits rays returning beyond them (f_{v,k} = 1)."""
    p = np.asarray(xyz, dtype=np.float64)
    r = np.linalg.norm(p, axis=1)
    keep = r > 1.5 * grid.voxel_m
    p, r = p[keep], r[keep]
    if p.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    u = p / r[:, None]
    step = 0.5 * grid.voxel_m
    n_s = int(np.floor(grid.radius_m / step))
    s = step * np.arange(1, n_s + 1, dtype=np.float64)  # (S,)
    limit = np.minimum(r - grid.voxel_m, grid.radius_m)  # (N,)
    counts = np.zeros(grid.count, dtype=np.int64)
    batch = max(1, 2_000_000 // max(n_s, 1))
    for b0 in range(0, p.shape[0], batch):
        ub = u[b0 : b0 + batch]
        lb = limit[b0 : b0 + batch]
        pts = ub[:, None, :] * s[None, :, None]  # (B, S, 3)
        flat = grid.index(pts)  # (B, S)
        valid = (s[None, :] <= lb[:, None]) & (flat >= 0)
        first = np.ones_like(valid)
        first[:, 1:] = flat[:, 1:] != flat[:, :-1]
        sel = valid & first
        counts += np.bincount(flat[sel], minlength=grid.count)
    return np.flatnonzero(counts >= min_hits).astype(np.int64)


def _rig_voxels(
    grid: VoxelGrid, boxes: tuple[tuple[float, float, float, float, float, float], ...]
) -> Int64[np.ndarray, " R"]:
    """Voxels of the fixed rig mask M_0: centres inside any configured box (m, frame L)."""
    if not boxes:
        return np.zeros(0, dtype=np.int64)
    c = grid.centres(np.arange(grid.count, dtype=np.int64))
    inside = np.zeros(grid.count, dtype=bool)
    for b in boxes:
        lo = np.array(b[:3])
        hi = np.array(b[3:])
        inside |= np.all((c >= lo) & (c <= hi), axis=1)
    return np.flatnonzero(inside).astype(np.int64)


def _safe_motion(
    kind: Int8[np.ndarray, "P V"],
    axis: Float64[np.ndarray, "P V 3"],
    sigma: Float64[np.ndarray, "P V"],
    disp: Float64[np.ndarray, "P V 3"],
) -> Float64[np.ndarray, "P V"]:
    """Discounted motion d^safe of a voxel's structure (eq:body-normal-safe, eq:body-line-safe).

    Args:
        kind: FIT_NONE, FIT_SURFACE or FIT_LINE.
        axis: normal n (surfaces) or line direction e (lines), unit, frame L.
        sigma: angular uncertainty of ``axis`` (rad).
        disp: Delta = (Q_kl - I) c_v (m, frame L).

    Returns:
        surface: |n^T Delta| - sigma_n |(I - n n^T) Delta|;
        line: |(I - e e^T) Delta| - sigma_e |e^T Delta|;
        no fit: |Delta| (m). May be negative.
    """
    full_sq = np.sum(disp * disp, axis=2)
    along = np.abs(np.sum(axis * disp, axis=2))
    across = np.sqrt(np.maximum(full_sq - along * along, 0.0))
    surface = along - sigma * across
    line = across - sigma * along
    no_fit: Float64[np.ndarray, "P V"] = np.sqrt(full_sq)
    other: Float64[np.ndarray, "P V"] = np.where(kind == FIT_LINE, line, no_fit)
    out: Float64[np.ndarray, "P V"] = np.where(kind == FIT_SURFACE, surface, other)
    return out


def _chunk_mask(
    hits: list[WindowHits],
    frees: list[Int64[np.ndarray, " F"]],
    rot_l: Float64[np.ndarray, "K 3 3"],
    grid: VoxelGrid,
    cfg: BodyMaskConfig,
    rot_seg: Int64[np.ndarray, " K"] | None = None,
) -> tuple[Int64[np.ndarray, " M"], float]:
    """Masked voxels of one chunk before dilation (eq:body-score, eq:body-test).

    With Q_kl = R_k^T R_l the rotation in L between windows and
    Delta = (Q_kl - I) c_v, the pair is informative when v is hit in at least one
    window and d^safe >= 3 s_b (eq:body-normal-safe for surfaces, eq:body-line-safe
    for lines, |Delta| without a fit). The fit of window k is used; if v is not
    hit in k, the fit of window l with Q_lk = Q_kl^T (the same test seen from l).

    Args:
        hits: per window, hit voxels with their PCA fits.
        frees: per window, pass-through voxel indices.
        rot_l: per window, orientation of L relative to the session start, shape (K, 3, 3).
        rot_seg: per window, the gap-free IMU segment its rotation comes from; -1
            when no IMU sample lies near the window. Only pairs within one segment
            carry evidence: a rotation integrated across an outage is invented.
            None: one segment.

    Returns:
        Masked voxel indices, and the fraction of hit voxels with >= P_min informative pairs.
    """
    k = len(hits)
    cand = np.unique(np.concatenate([w.voxels for w in hits])) if k else np.zeros(0, np.int64)
    if k < 2 or cand.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), 0.0
    nv = cand.shape[0]
    h = np.zeros((k, nv), dtype=bool)
    f = np.zeros((k, nv), dtype=bool)
    axis = np.zeros((k, nv, 3), dtype=np.float64)
    kind = np.zeros((k, nv), dtype=np.int8)
    sigma = np.zeros((k, nv), dtype=np.float64)
    for i in range(k):
        pos_h = np.searchsorted(cand, hits[i].voxels)
        h[i, pos_h] = True
        axis[i, pos_h] = hits[i].axis
        kind[i, pos_h] = hits[i].kind
        sigma[i, pos_h] = hits[i].sigma
        fi = frees[i]
        pos = np.searchsorted(cand, fi)
        ok = (pos < cand.shape[0]) & (cand[np.minimum(pos, cand.shape[0] - 1)] == fi)
        f[i, pos[ok]] = True
    centres = grid.centres(cand)
    kk, ll = np.triu_indices(k, 1)
    if rot_seg is not None:
        same = (rot_seg[kk] == rot_seg[ll]) & (rot_seg[kk] >= 0)
        kk, ll = kk[same], ll[same]
    num = np.zeros(cand.shape[0], dtype=np.int64)
    den = np.zeros(cand.shape[0], dtype=np.int64)
    npairs = np.zeros(cand.shape[0], dtype=np.int64)
    thresh = cfg.informative_factor * cfg.voxel_m
    batch = max(1, 6_000_000 // (3 * nv))
    eye = np.eye(3)
    for b0 in range(0, kk.shape[0], batch):
        kb, lb = kk[b0 : b0 + batch], ll[b0 : b0 + batch]
        # Q_kl = R_k^T R_l (R_k = R_{L0 Lk}); eq:body-normal-motion.
        q = np.swapaxes(rot_l[kb], 1, 2) @ rot_l[lb]  # (P, 3, 3)
        disp_k = np.einsum("pij,vj->pvi", q - eye, centres)  # (Q_kl - I) c, (P, V, 3)
        disp_l = np.einsum("pji,vj->pvi", q, centres) - centres  # (Q_lk - I) c
        d_k = _safe_motion(kind[kb], axis[kb], sigma[kb], disp_k)
        d_l = _safe_motion(kind[lb], axis[lb], sigma[lb], disp_l)
        hk, hl = h[kb], h[lb]
        # Fit from window k; from l if v is not hit in k. A pair hitting v in
        # neither window carries no evidence and does not count to P_min.
        d: Float64[np.ndarray, "P V"] = np.where(hk, d_k, d_l)
        inf = (hk | hl) & (d >= thresh)
        num += np.sum(inf & hk & hl, axis=0)
        den += np.sum(inf & (hk | hl), axis=0)
        npairs += np.sum(inf, axis=0)  # |P_v|
    # f_{v,k} needs h_{v,k} = 0: the whole neighbourhood was seen empty, the same
    # scale as the hit (sec:body-mask, pass-through).
    f &= ~h
    s = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    f_den = np.sum(h | f, axis=0)
    fv = np.where(f_den > 0, np.sum(f, axis=0) / np.maximum(f_den, 1), 1.0)
    masked = (npairs >= cfg.min_pairs) & (s >= cfg.min_score) & (fv <= cfg.max_free)
    coverage = float(np.mean(npairs >= cfg.min_pairs))
    return cand[masked], coverage


def _fits_of(
    cand: Int64[np.ndarray, " M"], hits: list[WindowHits]
) -> tuple[
    Bool[np.ndarray, "K M"],
    Int8[np.ndarray, "K M"],
    Float64[np.ndarray, "K M 3"],
    Float64[np.ndarray, "K M 3"],
]:
    """Per window: hit flag, fit kind, axis and centroid of the voxels ``cand`` (sorted)."""
    k, m = len(hits), cand.shape[0]
    hit = np.zeros((k, m), dtype=bool)
    kind = np.zeros((k, m), dtype=np.int8)
    axis = np.zeros((k, m, 3), dtype=np.float64)
    centre = np.zeros((k, m, 3), dtype=np.float64)
    for i, wh in enumerate(hits):
        pos = np.searchsorted(cand, wh.voxels)
        ok = (pos < m) & (cand[np.minimum(pos, m - 1)] == wh.voxels)
        p, j = pos[ok], np.flatnonzero(ok)
        hit[i, p] = True
        kind[i, p] = wh.kind[j]
        axis[i, p] = wh.axis[j]
        centre[i, p] = wh.centre[j]
    return hit, kind, axis, centre


def _fit_distance(
    kind: Int8[np.ndarray, " Q"],
    axis: Float64[np.ndarray, "Q 3"],
    centre: Float64[np.ndarray, "Q 3"],
    x: Float64[np.ndarray, "Q 3"],
) -> Float64[np.ndarray, " Q"]:
    """Distance of points x from a fitted plane (surface) or line through ``centre`` (m)."""
    rel: Float64[np.ndarray, "Q 3"] = x - centre
    along: Float64[np.ndarray, " Q"] = np.sum(rel * axis, axis=1)
    across: Float64[np.ndarray, " Q"] = np.sqrt(
        np.maximum(np.sum(rel * rel, axis=1) - along * along, 0.0)
    )
    out: Float64[np.ndarray, " Q"] = np.where(kind == FIT_SURFACE, np.abs(along), across)
    return out


def _joins_patch(
    i: int,
    u: int,
    hit: Bool[np.ndarray, "K M"],
    kind: Int8[np.ndarray, "K M"],
    axis: Float64[np.ndarray, "K M 3"],
    centre: Float64[np.ndarray, "K M 3"],
    cos_max: float,
    s_b: float,
) -> bool:
    """Whether candidate u joins the vetoed patch of candidate i (boundary guard).

    sec:body-mask: coplanarity is judged per window, only between fits of the
    same kind (axes within the angle, each centre within s_b of the other's plane
    or line), and must hold in at least half of the windows in which both voxels
    have fits. A window where the fits differ in kind counts as a failure.

    A voxel without a fit (none in any window where i has one) joins when the
    centroid of its returns lies within s_b of i's plane or line in at least half
    of the windows where both are hit and i has a fit; the caller then lets it
    carry i's fit (``_carries_fit``).
    """
    base = hit[:, i] & hit[:, u] & (kind[:, i] != FIT_NONE)
    both_fit = base & (kind[:, u] != FIT_NONE)
    n_both = int(np.count_nonzero(both_fit))
    if n_both:
        same = both_fit & (kind[:, u] == kind[:, i])
        if not same.any():
            return False
        cosang = np.abs(np.sum(axis[same, i] * axis[same, u], axis=1))
        off_u = _fit_distance(kind[same, i], axis[same, i], centre[same, i], centre[same, u])
        off_i = _fit_distance(kind[same, u], axis[same, u], centre[same, u], centre[same, i])
        n_ok = int(np.count_nonzero((cosang >= cos_max) & (off_u <= s_b) & (off_i <= s_b)))
        return n_ok >= 0.5 * n_both
    no_fit = base & (kind[:, u] == FIT_NONE)
    n_no_fit = int(np.count_nonzero(no_fit))
    if n_no_fit == 0:
        return False
    off = _fit_distance(kind[no_fit, i], axis[no_fit, i], centre[no_fit, i], centre[no_fit, u])
    return int(np.count_nonzero(off <= s_b)) >= 0.5 * n_no_fit


def _carries_fit(
    i: int,
    u: int,
    hit: Bool[np.ndarray, "K M"],
    kind: Int8[np.ndarray, "K M"],
) -> bool:
    """Whether u, joining through i, is a voxel without a fit (so it carries i's fit)."""
    base = hit[:, i] & hit[:, u] & (kind[:, i] != FIT_NONE)
    return not bool(np.any(base & (kind[:, u] != FIT_NONE)))


def _boundary_guard(
    masked: Int64[np.ndarray, " C"],
    hits: list[WindowHits],
    shells: list[Float64[np.ndarray, "S 3"]],
    grid: VoxelGrid,
    cfg: BodyMaskConfig,
) -> Int64[np.ndarray, " D"]:
    """Veto candidates whose fit continues outside the ball (sec:body-mask, boundary guard).

    A candidate within ``guard_band_factor * s_b`` of the ball edge is vetoed if, in
    at least ``guard_support_fraction`` of the windows in which it is hit, at least
    n_min shell returns (r_b < |x| <= r_b + shell) lie within s_b of its fitted
    plane or line and within ``guard_support_radius_m`` of c_v. Voxels without a fit
    in a window give no support in that window. The veto spreads through
    26-connected candidates that are coplanar with it (see ``_joins_patch``);
    a candidate without a fit joins when its returns lie on the patch's fit and
    then carries that fit unchanged, so the spreading continues through it and a
    chain of such voxels cannot bend the plane (sec:body-mask).

    Args:
        masked: candidate voxels passing eq:body-test, sorted.
        hits: per window of the chunk, hit voxels with their fits.
        shells: per window, returns in the support shell (m, frame L), shape (S, 3).

    Returns:
        The candidates that survive the guard, sorted.
    """
    if masked.shape[0] == 0 or not hits:
        return masked
    c = grid.centres(masked)
    edge = np.linalg.norm(c, axis=1) > cfg.radius_m - cfg.guard_band_factor * cfg.voxel_m
    if not edge.any():
        return masked
    hit, kind, axis, centre = _fits_of(masked, hits)
    k = len(hits)
    supported = np.zeros(masked.shape[0], dtype=np.int64)
    edge_idx = np.flatnonzero(edge)
    for w in range(k):
        q = edge_idx[hit[w, edge_idx] & (kind[w, edge_idx] != FIT_NONE)]
        if q.shape[0] == 0 or shells[w].shape[0] < cfg.min_hits:
            continue
        tree = _libs.spatial().cKDTree(shells[w])
        near: list[list[int]] = tree.query_ball_point(c[q], r=cfg.guard_support_radius_m)
        for j, idx in zip(q.tolist(), near, strict=True):
            if len(idx) < cfg.min_hits:
                continue
            x: Float64[np.ndarray, "Q 3"] = shells[w][np.asarray(idx, dtype=np.int64)]
            n_pts = int(x.shape[0])
            kind_wj = int(kind[w, j])
            dist = _fit_distance(
                np.full(n_pts, kind_wj, dtype=np.int8),
                np.broadcast_to(axis[w, j], (n_pts, 3)),
                np.broadcast_to(centre[w, j], (n_pts, 3)),
                x,
            )
            if int(np.count_nonzero(dist <= cfg.voxel_m)) >= cfg.min_hits:
                supported[j] += 1
    n_hit = hit.sum(axis=0)
    veto = edge & (n_hit > 0) & (supported >= cfg.guard_support_fraction * n_hit)
    if not veto.any():
        return masked

    # Spread the veto through connected, coplanar candidates (a floor patch as a whole).
    cos_max = np.cos(np.radians(cfg.guard_coplanar_deg))
    g = grid.size
    ijk = np.stack(np.unravel_index(masked, (g, g, g)), axis=1)
    pos_of = {int(v): i for i, v in enumerate(masked.tolist())}
    offsets = [
        (a, b, d)
        for a in (-1, 0, 1)
        for b in (-1, 0, 1)
        for d in (-1, 0, 1)
        if (a, b, d) != (0, 0, 0)
    ]
    # Fits used when a vetoed voxel spreads the veto: its own, or the fit it
    # carries (copied once from the neighbour it joined through, never re-estimated).
    # Its own returns (hit, kind, axis, centre) are still what others compare with.
    s_hit, s_kind, s_axis, s_centre = hit.copy(), kind.copy(), axis.copy(), centre.copy()
    stack = np.flatnonzero(veto).tolist()
    while stack:
        i = stack.pop()
        for da, db, dd in offsets:
            nb = ijk[i] + (da, db, dd)
            if np.any(nb < 0) or np.any(nb >= g):
                continue
            u = pos_of.get(int(np.ravel_multi_index(tuple(nb), (g, g, g))))
            if u is None or veto[u]:
                continue
            p_hit = np.stack([s_hit[:, i], hit[:, u]], axis=1)
            p_kind = np.stack([s_kind[:, i], kind[:, u]], axis=1)
            p_axis = np.stack([s_axis[:, i], axis[:, u]], axis=1)
            p_centre = np.stack([s_centre[:, i], centre[:, u]], axis=1)
            if _joins_patch(0, 1, p_hit, p_kind, p_axis, p_centre, cos_max, cfg.voxel_m):
                veto[u] = True
                if _carries_fit(0, 1, p_hit, p_kind):
                    s_hit[:, u], s_kind[:, u] = s_hit[:, i], s_kind[:, i]
                    s_axis[:, u], s_centre[:, u] = s_axis[:, i], s_centre[:, i]
                stack.append(u)
    return masked[~veto]


def compute_body_mask(
    pt_t_ns: Int64[np.ndarray, " N"],
    pt_xyz: Float32[np.ndarray, "N 3"],
    imu_t_ns: Int64[np.ndarray, " M"],
    gyro: Float64[np.ndarray, "M 3"],
    gyro_bias: Float64[np.ndarray, "3"],
    r_bl: Float64[np.ndarray, "3 3"],
    cfg: BodyMaskConfig,
) -> BodyMask:
    """Sensor-fixed voxel mask per chunk and per-point labels (sec:body-mask).

    Args:
        pt_t_ns: point times (ns, host clock), sorted, shape (N,).
        pt_xyz: points (m, frame L), shape (N, 3).
        imu_t_ns: IMU times (ns, host clock), sorted, shape (M,).
        gyro: angular velocity (rad/s, frame B), shape (M, 3).
        gyro_bias: b_g from the static start (rad/s), shape (3,).
        r_bl: rotation of the extrinsic T_BL, shape (3, 3).
        cfg: body-mask parameters.

    Returns:
        The body mask record.
    """
    grid = VoxelGrid.make(cfg.voxel_m, cfg.radius_m, cfg.rig_boxes)
    n = int(pt_t_ns.shape[0])
    empty = BodyMask(
        np.zeros(0, np.int64),
        np.zeros(0, np.int64),
        np.zeros(0, dtype=np.bool_),
        np.zeros(1, np.int64),
        np.zeros(0, np.int32),
        np.zeros(n, dtype=np.bool_),
        grid,
    )
    if n == 0 or imu_t_ns.shape[0] < 2:
        return empty
    ball = grid.in_ball()
    rig = _rig_voxels(grid, cfg.rig_boxes)
    t_start = int(min(pt_t_ns[0], imu_t_ns[0]))
    t_end = int(max(pt_t_ns[-1], imu_t_ns[-1]))
    win_ns = round(cfg.window_s * 1e9)
    n_win = max(1, (t_end - t_start) // win_ns + 1)

    # Per-window sparse hits and pass-throughs (sec:body-mask, Grid and windows).
    w_of_pt = (pt_t_ns - t_start) // win_ns
    bounds = np.searchsorted(w_of_pt, np.arange(n_win + 1))
    flat_all = grid.index(pt_xyz)
    hits: list[WindowHits] = []
    frees: list[Int64[np.ndarray, " F"]] = []
    shells: list[Float64[np.ndarray, "S 3"]] = []
    rng_all = np.linalg.norm(pt_xyz, axis=1)
    in_shell = (rng_all > cfg.radius_m) & (rng_all <= cfg.radius_m + cfg.guard_shell_m)
    for w in range(n_win):
        a, b = int(bounds[w]), int(bounds[w + 1])
        hits.append(
            _window_hits(
                grid,
                flat_all[a:b],
                pt_xyz[a:b],
                cfg.min_hits,
                ball,
                cfg.min_fit_points,
                cfg.line_ratio,
                cfg.sigma_n_min_rad,
            )
        )
        frees.append(_window_free(grid, pt_xyz[a:b], cfg.min_hits))
        shells.append(np.asarray(pt_xyz[a:b][in_shell[a:b]], dtype=np.float64))

    # Orientation of L at each window midpoint (eq:body-rot): R_{L0 Lk} = R_LB R_{B0 Bk} R_BL.
    rot_b = gyro_rotations(imu_t_ns, gyro, gyro_bias)
    mid = t_start + win_ns * np.arange(n_win) + win_ns // 2
    near = nearest_sample(imu_t_ns, mid)
    # Gap-free IMU segments: rotations are compared only within one (no evidence
    # across an outage, where eq:body-rot would hold the last rate for the gap).
    gap_ns = round(cfg.max_imu_gap_s * 1e9)
    seg_of_sample = np.r_[0, np.cumsum(np.diff(imu_t_ns) > gap_ns)].astype(np.int64)
    rot_seg = np.where(np.abs(imu_t_ns[near] - mid) <= gap_ns, seg_of_sample[near], -1)
    rot_l = r_bl.T @ rot_b[near] @ r_bl

    # Chunks of T_c overlapping by half.
    chunk_ns = round(cfg.chunk_s * 1e9)
    hop_ns = max(win_ns, chunk_ns // 2)
    starts = list(range(t_start, max(t_start + 1, t_end - chunk_ns + hop_ns), hop_ns))
    t0s: list[int] = []
    t1s: list[int] = []
    inherited: list[bool] = []
    masks: list[Int64[np.ndarray, " M"]] = []
    prev = np.zeros(0, dtype=np.int64)
    for c0 in starts:
        c1 = min(c0 + chunk_ns, t_end + 1)
        ws = [w for w in range(n_win) if c0 <= int(mid[w]) < c1]
        raw, coverage = _chunk_mask(
            [hits[w] for w in ws], [frees[w] for w in ws], rot_l[ws], grid, cfg, rot_seg[ws]
        )
        raw = _boundary_guard(raw, [hits[w] for w in ws], [shells[w] for w in ws], grid, cfg)
        inherit = coverage < cfg.inherit_fraction
        chosen = prev if inherit else raw
        prev = chosen
        dense = np.zeros(grid.count, dtype=bool)
        dense[chosen] = True
        g = grid.size
        dilated = np.asarray(
            _libs.ndimage().binary_dilation(
                dense.reshape(g, g, g), structure=np.ones((3, 3, 3), dtype=np.bool_)
            ),
            dtype=np.bool_,
        ).ravel()
        dilated &= ball  # dilation stays within the ball (sec:body-mask)
        dilated[rig] = True
        masks.append(np.flatnonzero(dilated).astype(np.int64))
        t0s.append(c0)
        t1s.append(c1)
        inherited.append(inherit)

    # Label points by the chunk whose centre is nearest in time.
    centres_t = (np.array(t0s, dtype=np.int64) + np.array(t1s, dtype=np.int64)) // 2
    mids = (centres_t[:-1] + centres_t[1:]) // 2
    # Times are sorted, so each chunk's points are one contiguous slice: every point
    # is labelled once (a full scan per chunk would be quadratic in duration).
    bounds = np.searchsorted(pt_t_ns, mids, side="left")
    starts = np.r_[0, bounds].astype(np.int64)
    stops = np.r_[bounds, n].astype(np.int64)
    flag = np.zeros(n, dtype=bool)
    for c, mask in enumerate(masks):
        if mask.shape[0] == 0:
            continue
        a, b = int(starts[c]), int(stops[c])
        v = flat_all[a:b]
        flag[a:b] = (v >= 0) & np.isin(v, mask)
    offsets = np.r_[0, np.cumsum([m.shape[0] for m in masks])].astype(np.int64)
    voxels = np.concatenate(masks).astype(np.int32) if masks else np.zeros(0, dtype=np.int32)
    return BodyMask(
        np.array(t0s, dtype=np.int64),
        np.array(t1s, dtype=np.int64),
        np.array(inherited, dtype=bool),
        offsets,
        voxels,
        flag,
        grid,
    )
