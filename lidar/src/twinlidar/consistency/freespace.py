"""Free-space verification of loop edges (sec:fs-verification, eq:fs-violation).

Segment j's cloud yields surfels (0.1 m voxels with at least 20 points, a planar fit and
the extent test of eq:init-planarity: centre c, normal n, radius 0.07 m). A ray of
segment i (origin o, direction u, range r <= 8 m), placed in j's frame by the hypothesis,
violates a surfel when it meets the disc before its return: s* = n^T (c - o) / n^T u,
s* > 0, (r - s*)|n^T u| > m, |o + s* u - c| < 0.07 m, with m = max(3 sigma_n, 0.05 m)
(eq:normal-variance) and incidence |n^T u| > cos 80 deg. The violation rate is the
number of violating rays over the rays that reach a surfel disc, i.e. meet it with
s* > 0 and (r - s*)|n^T u| > -m [I: "pass within 0.07 m of a surfel"].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float32, Float64, Int64

from twinlidar.consistency.config import FreeSpaceConfig
from twinlidar.init.voxel_map import voxel_keys

_OFFSETS: Int64[np.ndarray, "27 3"] = (
    np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), axis=-1)
    .reshape(-1, 3)
    .astype(np.int64)
)
_BITS = 21
_SAMPLES_PER_BATCH = 4_000_000  # ray samples per batch (memory bound)


@dataclass(frozen=True)
class Surfels:
    """Surfels of a cloud (frame of that cloud).

    Attributes:
        centre: voxel centroids (m), shape (S, 3).
        normal: unit normals, shape (S, 3).
        voxel: packed 0.1 m voxel keys of the centres, shape (S,).
    """

    centre: Float64[np.ndarray, "S 3"]
    normal: Float64[np.ndarray, "S 3"]
    voxel: Int64[np.ndarray, " S"]

    @property
    def n(self) -> int:
        return int(self.centre.shape[0])


def surfels(
    x: Float32[np.ndarray, "N 3"] | Float64[np.ndarray, "N 3"], cfg: FreeSpaceConfig
) -> Surfels:
    """Surfels: voxels with >= ``surfel_min_points`` points, sqrt(lambda_0) below
    ``surfel_max_thickness_m`` (planar fit) and lambda_1 above
    (``surfel_min_extent_fraction`` * voxel)^2, the extent test of eq:init-planarity
    (sec:fs-verification): it rejects voxels holding a single scan line, whose normal is
    undetermined."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] == 0:
        return Surfels(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int64))
    keys, inv, cnt = np.unique(
        voxel_keys(x, cfg.surfel_voxel_m), return_inverse=True, return_counts=True
    )
    inv = inv.ravel()
    sel = cnt >= cfg.surfel_min_points
    s = np.stack([np.bincount(inv, x[:, c], keys.shape[0]) for c in range(3)], axis=-1)
    o = np.stack(
        [np.bincount(inv, x[:, a] * x[:, b], keys.shape[0]) for a in range(3) for b in range(3)],
        axis=-1,
    ).reshape(-1, 3, 3)
    n = cnt[sel].astype(np.float64)
    mean = s[sel] / n[:, None]
    cov = o[sel] / n[:, None, None] - mean[:, :, None] * mean[:, None, :]
    lam, vec = np.linalg.eigh(0.5 * (cov + np.swapaxes(cov, 1, 2)))
    lam = np.maximum(lam, 0.0)
    ext = cfg.surfel_min_extent_fraction * cfg.surfel_voxel_m
    flat = (np.sqrt(lam[:, 0]) < cfg.surfel_max_thickness_m) & (lam[:, 1] > ext * ext)
    return Surfels(mean[flat], vec[flat, :, 0], voxel_keys(mean[flat], cfg.surfel_voxel_m))


def _shift_keys(
    keys: Int64[np.ndarray, " S"], d: Int64[np.ndarray, "3"]
) -> Int64[np.ndarray, " S"]:
    mask = (1 << _BITS) - 1
    i = ((keys >> (2 * _BITS)) & mask) + d[0]
    j = ((keys >> _BITS) & mask) + d[1]
    k = (keys & mask) + d[2]
    return (i << (2 * _BITS)) | (j << _BITS) | k


def subsample_rays(
    x: Float32[np.ndarray, "N 3"], cell_m: float, rng: np.random.Generator
) -> Int64[np.ndarray, " M"]:
    """One return per ``cell_m`` cell of its endpoint (sec:fs-verification), chosen at
    random [I] with ``rng`` (sorted indices)."""
    if x.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    perm = rng.permutation(x.shape[0])
    _, first = np.unique(voxel_keys(np.asarray(x, np.float64)[perm], cell_m), return_index=True)
    return np.sort(perm[first]).astype(np.int64)


def violation_rate(
    o: Float64[np.ndarray, "R 3"],
    x: Float64[np.ndarray, "R 3"],
    surf: Surfels,
    cfg: FreeSpaceConfig,
    sigma_r_m: float,
    sigma_perp_rad: float,
) -> tuple[float, int, int]:
    """Violation rate of rays (origins ``o``, returns ``x``) against ``surf``, all in the
    surfels' frame (eq:fs-violation). Rays longer than ``max_range_m`` are not counted,
    nor ray-surfel crossings with incidence above ``max_incidence_deg``.

    Returns:
        (rate, violating rays, rays reaching a surfel disc); rate 0 with no such ray.
    """
    if o.shape[0] == 0 or surf.n == 0:
        return 0.0, 0, 0
    d = x - o
    rng_m = np.linalg.norm(d, axis=1)
    ok = rng_m > 1e-6
    ok &= rng_m <= cfg.max_range_m  # range limit r_fs (sec:fs-verification)
    o, d, rng_m = o[ok], d[ok], rng_m[ok]
    if o.shape[0] == 0:
        return 0.0, 0, 0
    cos_max = math.cos(math.radians(cfg.max_incidence_deg))
    u = d / rng_m[:, None]
    # Surfel lookup: every voxel within one step of a surfel's voxel maps to it.
    nk = np.concatenate([_shift_keys(surf.voxel, off) for off in _OFFSETS])
    ns = np.tile(np.arange(surf.n, dtype=np.int64), _OFFSETS.shape[0])
    order = np.argsort(nk, kind="stable")
    nk, ns = nk[order], ns[order]
    step = 0.5 * cfg.surfel_voxel_m
    reach = rng_m + cfg.margin_floor_m + cfg.surfel_radius_m  # beyond: never counted
    n_s = np.ceil(reach / step).astype(np.int64) + 1
    reached = np.zeros(o.shape[0], dtype=bool)
    violated = np.zeros(o.shape[0], dtype=bool)
    starts: Int64[np.ndarray, " R1"] = np.concatenate(
        [np.zeros(1, dtype=np.int64), np.cumsum(n_s)]
    ).astype(np.int64)
    r0 = 0
    while r0 < o.shape[0]:
        r1 = int(np.searchsorted(starts, int(starts[r0]) + _SAMPLES_PER_BATCH, side="right")) - 1
        r1 = max(r1, r0 + 1)
        cnt = n_s[r0:r1]
        ray = np.repeat(np.arange(r0, r1), cnt)
        j = np.arange(ray.shape[0]) - np.repeat(starts[r0:r1] - starts[r0], cnt)
        pts = o[ray] + u[ray] * (j * step)[:, None]
        rk = voxel_keys(pts, cfg.surfel_voxel_m)
        # Consecutive samples of a ray in the same voxel are one visit.
        new = np.r_[True, (rk[1:] != rk[:-1]) | (ray[1:] != ray[:-1])]
        ray_v, rk = ray[new], rk[new]
        lo = np.searchsorted(nk, rk, side="left")
        hi = np.searchsorted(nk, rk, side="right")
        m = hi - lo
        rr = np.repeat(ray_v, m)
        ss = ns[np.repeat(lo, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))]
        if rr.shape[0]:
            cand = np.unique(rr * np.int64(surf.n) + ss)
            rr, ss = cand // surf.n, cand % surf.n
            n_vec, c_vec = surf.normal[ss], surf.centre[ss]
            nu = np.einsum("ni,ni->n", n_vec, u[rr])
            good = np.abs(nu) > cos_max  # incidence limit (sec:fs-verification)
            rr, ss, nu, n_vec, c_vec = rr[good], ss[good], nu[good], n_vec[good], c_vec[good]
            s_star = np.einsum("ni,ni->n", n_vec, c_vec - o[rr]) / nu
            hit = o[rr] + u[rr] * s_star[:, None]
            on_disc = np.linalg.norm(hit - c_vec, axis=1) < cfg.surfel_radius_m
            r = rng_m[rr]
            cos2 = nu * nu
            sig_n = np.sqrt(sigma_r_m**2 * cos2 + (sigma_perp_rad * r) ** 2 * (1.0 - cos2))
            margin = np.maximum(3.0 * sig_n, cfg.margin_floor_m)
            # eq:fs-violation: the margin bounds the depth behind the plane,
            # (r - s*)|n.u| > m, i.e. s* < r - m / |n.u|.
            margin = margin / np.abs(nu)
            reach_ok = on_disc & (s_star > 0.0) & (s_star < r + margin)
            viol = on_disc & (s_star > 0.0) & (s_star < r - margin)
            reached[rr[reach_ok]] = True
            violated[rr[viol]] = True
        r0 = r1
    n_reach = int(np.count_nonzero(reached))
    n_viol = int(np.count_nonzero(violated))
    return (n_viol / n_reach if n_reach else 0.0), n_viol, n_reach
