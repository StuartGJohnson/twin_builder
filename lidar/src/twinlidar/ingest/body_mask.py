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
    """Dense voxel grid in L covering the ball |x| <= radius (sec:body-mask, Grid).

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
    def make(voxel_m: float, radius_m: float) -> VoxelGrid:
        return VoxelGrid(voxel_m, radius_m, int(np.ceil(radius_m / voxel_m)))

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


@dataclass(frozen=True)
class WindowHits:
    """Hit voxels of one window and the PCA fit of the local structure (sec:body-mask).

    Attributes:
        voxels: hit voxel indices (h_{v,k} = 1), sorted, shape (H,).
        kind: FIT_NONE (< min_fit_points returns), FIT_SURFACE or FIT_LINE, shape (H,).
        axis: surface normal e_0 or line direction e_2 (unit, frame L), shape (H, 3).
        sigma: its angular uncertainty (rad): sigma_n = max(sqrt(l0/l1), s_min) for
            surfaces, sigma_e = max(sqrt(l1/l2), s_min) for lines, shape (H,).
    """

    voxels: Int64[np.ndarray, " H"]
    kind: Int8[np.ndarray, " H"]
    axis: Float64[np.ndarray, "H 3"]
    sigma: Float64[np.ndarray, " H"]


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
            hit, np.zeros(0, np.int8), np.zeros((0, 3), np.float64), np.zeros(0, np.float64)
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
    return WindowHits(hit, kind, axis, sigma)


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
    s = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    f_den = np.sum(h | f, axis=0)
    fv = np.where(f_den > 0, np.sum(f, axis=0) / np.maximum(f_den, 1), 1.0)
    masked = (npairs >= cfg.min_pairs) & (s >= cfg.min_score) & (fv <= cfg.max_free)
    coverage = float(np.mean(npairs >= cfg.min_pairs))
    return cand[masked], coverage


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
    grid = VoxelGrid.make(cfg.voxel_m, cfg.radius_m)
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

    # Orientation of L at each window midpoint (eq:body-rot): R_{L0 Lk} = R_LB R_{B0 Bk} R_BL.
    rot_b = gyro_rotations(imu_t_ns, gyro, gyro_bias)
    mid = t_start + win_ns * np.arange(n_win) + win_ns // 2
    near = np.clip(np.searchsorted(imu_t_ns, mid), 0, imu_t_ns.shape[0] - 1)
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
            [hits[w] for w in ws], [frees[w] for w in ws], rot_l[ws], grid, cfg
        )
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
        dilated[rig] = True
        masks.append(np.flatnonzero(dilated).astype(np.int64))
        t0s.append(c0)
        t1s.append(c1)
        inherited.append(inherit)

    # Label points by the chunk whose centre is nearest in time.
    centres_t = (np.array(t0s, dtype=np.int64) + np.array(t1s, dtype=np.int64)) // 2
    mids = (centres_t[:-1] + centres_t[1:]) // 2
    chunk_of_pt = np.searchsorted(mids, pt_t_ns, side="right")
    flag = np.zeros(n, dtype=bool)
    for c, mask in enumerate(masks):
        sel = (chunk_of_pt == c) & (flat_all >= 0)
        if mask.shape[0]:
            flag[sel] = np.isin(flat_all[sel], mask, assume_unique=False)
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
