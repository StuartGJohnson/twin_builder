"""Free-space votes against the plane map (sec:fs-votes).

A ray crosses planar leaf v illegally when it meets the leaf's plane before its own
return, by more than the margin, at a point inside an occupied 0.1 m sub-cell of v. The
margin is compared with the return's depth behind the plane, (r - s*) |n^T u| > m with
m = max(3 sigma_n, 0.05 m), which is how Chapter 6 defines it for eq:fs-violation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar import _libs
from twinlidar.plane_refinement.config import VotesConfig
from twinlidar.plane_refinement.voxels import NoiseModel, PlaneMap, Rays, normal_variance

_SUB_BITS: int = 6  # sub-cell index bits per axis (2 m / 0.1 m = 20 cells)


@dataclass(frozen=True)
class Votes:
    """Free-space votes per leaf.

    Attributes:
        through: illegal crossings, shape (V,).
        hit: returns of the ray subsample in the leaf, shape (V,).
        flagged: f_v and through_v above the thresholds, shape (V,).
    """

    through: Int64[np.ndarray, " V"]
    hit: Int64[np.ndarray, " V"]
    flagged: Bool[np.ndarray, " V"]

    @property
    def fraction(self) -> Float64[np.ndarray, " V"]:
        """f_v = through_v / (through_v + hit_v)."""
        return self.through / np.maximum(self.through + self.hit, 1)


def _pack(leaf: np.ndarray, cell: np.ndarray) -> Int64[np.ndarray, " N"]:
    c = cell.astype(np.int64)
    return (
        (leaf.astype(np.int64) << (3 * _SUB_BITS))
        | (c[:, 0] << (2 * _SUB_BITS))
        | (c[:, 1] << _SUB_BITS)
        | c[:, 2]
    )


def support_cells(
    pmap: PlaneMap, x: Float64[np.ndarray, "N 3"], subcell_m: float
) -> Int64[np.ndarray, " C"]:
    """Sorted packed keys (leaf, sub-cell) of the occupied sub-cells: each leaf's support.

    Sub-cells are counted from the leaf's lowest corner; ``x`` are all returns (m, W).
    """
    on = np.flatnonzero(pmap.leaf >= 0)
    v = pmap.leaf[on]
    cell = np.maximum(np.floor((x[on] - pmap.lo[v]) / subcell_m), 0.0)
    return np.unique(_pack(v, cell))


def through_counts_numpy(
    pmap: PlaneMap,
    support: Int64[np.ndarray, " C"],
    rays: Rays,
    cfg: VotesConfig,
    noise: NoiseModel,
    batch: int = 20_000_000,
) -> Int64[np.ndarray, " V"]:
    """Reference of the DDA traversal: every ray against every leaf."""
    out = np.zeros(pmap.n_leaves, dtype=np.int64)
    n_rays = rays.r.shape[0]
    if n_rays == 0 or support.shape[0] == 0:
        return out
    step = max(batch // n_rays, 1)
    for a in range(0, pmap.n_leaves, step):
        v = np.arange(a, min(a + step, pmap.n_leaves), dtype=np.int64)
        n, c = pmap.normal[v], pmap.centre[v]
        nu = rays.u @ n.T  # (R, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (np.einsum("vi,vi->v", n, c) - rays.o @ n.T) / nu
        depth = (rays.r[:, None] - s) * np.abs(nu)
        # Cheap tests first: before the return, by at least the margin's floor.
        ri, ci = np.nonzero((s > 0.0) & (depth > cfg.margin_floor_m))
        s, depth = s[ri, ci], depth[ri, ci]
        vi: Int64[np.ndarray, " H"] = v[ci]
        s2 = normal_variance(pmap.normal[vi], rays.u[ri], rays.r[ri], noise)
        ok = depth > 3.0 * np.sqrt(s2)
        ri, vi, s = ri[ok], vi[ok], s[ok]
        local = rays.o[ri] + s[:, None] * rays.u[ri] - pmap.lo[vi]
        inside = np.all((local >= 0.0) & (local < pmap.size[vi, None]), axis=1)
        key = _pack(vi[inside], np.floor(local[inside] / cfg.subcell_m))
        pos = np.minimum(np.searchsorted(support, key), support.shape[0] - 1)
        out += np.bincount(vi[inside][support[pos] == key], minlength=pmap.n_leaves)
    return out


def free_space_votes(
    pmap: PlaneMap,
    rays: Rays,
    ray_index: Int64[np.ndarray, " R"],
    cfg: VotesConfig,
    noise: NoiseModel,
    grid_offset_m: float,
) -> Votes:
    """Votes of the rays ``ray_index`` against every leaf of ``pmap`` (sec:fs-votes).

    Args:
        pmap: the plane map; its ``leaf`` refers to the returns of ``rays``.
        rays: all returns placed in W; the leaf's support uses all of them.
        ray_index: the subsample whose rays are traversed.
        cfg: thresholds.
        noise: per-return noise model, for the margin.
        grid_offset_m: grid origin of the voxel map (m).
    """
    support = support_cells(pmap, rays.x, cfg.subcell_m)
    sub = Rays(rays.x[ray_index], rays.o[ray_index], rays.u[ray_index], rays.r[ray_index])
    core = _libs.core()
    if core is None:
        through = through_counts_numpy(pmap, support, sub, cfg, noise)
    else:
        through = core.through_counts(
            pmap.root_m,
            grid_offset_m,
            pmap.lo,
            pmap.size,
            pmap.centre,
            pmap.normal,
            support,
            sub.o,
            sub.u,
            sub.r,
            cfg.subcell_m,
            cfg.margin_floor_m,
            noise.sigma_r_m,
            noise.sigma_perp_rad,
        )
    leaf = pmap.leaf[ray_index]
    hit = np.bincount(leaf[leaf >= 0], minlength=pmap.n_leaves).astype(np.int64)
    f = through / np.maximum(through + hit, 1)
    flagged = (f > cfg.max_through_fraction) & (through >= cfg.min_through)
    return Votes(through, hit, flagged)


@dataclass(frozen=True)
class SegmentVerdict:
    """What the flagged leaves say about each segment (sec:fs-votes, Misplaced segments).

    Attributes:
        share: q_S, the segment's share of all returns in flagged leaves, shape (J,).
        owned: leaves in which the segment holds more than half of the returns, shape (J,).
        owned_flagged: how many of those are flagged, shape (J,).
        misplaced: q_S and g_S above their limits, shape (J,).
    """

    share: Float64[np.ndarray, " J"]
    owned: Int64[np.ndarray, " J"]
    owned_flagged: Int64[np.ndarray, " J"]
    misplaced: Bool[np.ndarray, " J"]

    @property
    def flagged_fraction(self) -> Float64[np.ndarray, " J"]:
        """g_S, the flagged fraction of the owned leaves; 0 without any."""
        return self.owned_flagged / np.maximum(self.owned, 1)


def judge_segments(
    leaf: Int64[np.ndarray, " N"],
    segment_of: Int64[np.ndarray, " N"],
    flagged: Bool[np.ndarray, " V"],
    n_segments: int,
    cfg: VotesConfig,
) -> SegmentVerdict:
    """Split the leaves' returns by segment and find misplaced segments (sec:fs-votes).

    Args:
        leaf: leaf of each return (-1: none).
        segment_of: segment of each return (-1: none).
        flagged: flagged leaves.
        n_segments: J.
        cfg: limits.
    """
    v = int(flagged.shape[0])
    on = (leaf >= 0) & (segment_of >= 0)
    count = np.bincount(leaf[on] * n_segments + segment_of[on], minlength=v * n_segments)
    count = count.reshape(v, n_segments)
    in_flagged = count[flagged].sum(axis=0)
    share = in_flagged / max(int(in_flagged.sum()), 1)
    owner = 2 * count > count.sum(axis=1, keepdims=True)
    owned = np.count_nonzero(owner, axis=0).astype(np.int64)
    owned_flagged = np.count_nonzero(owner[flagged], axis=0).astype(np.int64)
    misplaced = (share > cfg.misplaced_share) & (owned_flagged > cfg.misplaced_flagged * owned)
    return SegmentVerdict(share, owned, owned_flagged, misplaced)
