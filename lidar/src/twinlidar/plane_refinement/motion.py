"""Motion check for non-planar returns (sec:motion-check).

Runs once on the final map. A moving object fills a small cell briefly, with rays passing
through the same space before or after; vegetation and railings mix hits and pass-throughs
on every visit. Only labels change, from non-planar to dynamic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar import _libs
from twinlidar.init.voxel_map import voxel_keys
from twinlidar.plane_refinement.config import MotionConfig
from twinlidar.plane_refinement.voxels import Rays


@dataclass(frozen=True)
class Cells:
    """The cells that hold non-planar returns, and those returns.

    Attributes:
        key: packed cell indices (``voxel_keys`` of x minus the grid offset), ascending,
            shape (C,).
        start: cell c holds the points start[c] to start[c + 1] - 1, shape (C + 1,).
        point: indices of the returns, sorted by cell, shape (P,).
        x: their positions (m, W), shape (P, 3).
        lo: lowest corner of each cell (m, W), shape (C, 3).
    """

    key: Int64[np.ndarray, " C"]
    start: Int64[np.ndarray, " C1"]
    point: Int64[np.ndarray, " P"]
    x: Float64[np.ndarray, "P 3"]
    lo: Float64[np.ndarray, "C 3"]

    @property
    def n(self) -> int:
        return int(self.key.shape[0])


@dataclass(frozen=True)
class MotionResult:
    """Outcome of :func:`motion_check`.

    Attributes:
        moving: returns to relabel dynamic, shape (N,).
        cells: cells examined.
        moving_cells: cells found moving.
        occupied, empty, mixed: bins of each class, shape (C,).
    """

    moving: Bool[np.ndarray, " N"]
    cells: int
    moving_cells: int
    occupied: Int64[np.ndarray, " C"]
    empty: Int64[np.ndarray, " C"]
    mixed: Int64[np.ndarray, " C"]


def build_cells(
    x: Float64[np.ndarray, "N 3"],
    candidate: Bool[np.ndarray, " N"],
    cell_m: float,
    grid_offset_m: float,
) -> Cells:
    """The cells of the ``candidate`` (non-planar) returns; ``x`` are positions (m, W)."""
    idx = np.flatnonzero(candidate)
    keys = voxel_keys(x[idx] - grid_offset_m, cell_m)
    order = np.argsort(keys, kind="stable")
    idx, keys = idx[order], keys[order]
    key, first = np.unique(keys, return_index=True)
    start = np.r_[first, idx.shape[0]].astype(np.int64)
    pts = x[idx]
    lo = np.floor((pts[first] - grid_offset_m) / cell_m) * cell_m + grid_offset_m
    return Cells(key, start, idx.astype(np.int64), pts, lo)


def cell_passes_numpy(
    cells: Cells, rays: Rays, cfg: MotionConfig
) -> tuple[Int64[np.ndarray, " H"], Int64[np.ndarray, " H"]]:
    """Reference of the DDA traversal: every ray against every cell.

    A ray passes cell c when it traverses c, ends at least ``beyond_m`` behind the far side
    of c along the ray, and passes within ``near_m`` of a non-planar return of c.

    Returns:
        (ray, cell) of every pass, sorted by ray and then cell.
    """
    ray_of: list[Int64[np.ndarray, " h"]] = []
    cell_of: list[Int64[np.ndarray, " h"]] = []
    for c in range(cells.n):
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (cells.lo[c] - rays.o) / rays.u
            b = (cells.lo[c] + cfg.cell_m - rays.o) / rays.u
        enter = np.fmax.reduce(np.fmin(a, b), axis=1)
        leave = np.fmin.reduce(np.fmax(a, b), axis=1)
        # A direction component of 0 gives infinities, which bound nothing if inside.
        parallel = (rays.u == 0.0) & ((rays.o < cells.lo[c]) | (rays.o >= cells.lo[c] + cfg.cell_m))
        hit = (leave > np.maximum(enter, 0.0)) & (rays.r - leave >= cfg.beyond_m)
        i = np.flatnonzero(hit & ~parallel.any(axis=1))
        d = cells.x[cells.start[c] : cells.start[c + 1]][None, :, :] - rays.o[i][:, None, :]
        along = np.einsum("rpi,ri->rp", d, rays.u[i])
        off2 = np.einsum("rpi,rpi->rp", d, d) - along**2
        near = i[np.any(off2 <= cfg.near_m**2, axis=1)]
        ray_of.append(near)
        cell_of.append(np.full(int(near.shape[0]), c, dtype=np.int64))
    if not ray_of:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ray, cell = np.concatenate(ray_of), np.concatenate(cell_of)
    order = np.lexsort((cell, ray))
    return ray[order], cell[order]


def cell_passes(
    cells: Cells, rays: Rays, cfg: MotionConfig, grid_offset_m: float
) -> tuple[Int64[np.ndarray, " H"], Int64[np.ndarray, " H"]]:
    """:func:`cell_passes_numpy`, by the extension if it is built; rays keep their order,
    the cells of one ray are in the order the ray meets them."""
    core = _libs.core()
    if core is None:
        return cell_passes_numpy(cells, rays, cfg)
    ray, cell = core.cell_passes(
        cells.key,
        cells.start,
        cells.x,
        rays.o,
        rays.u,
        rays.r,
        cfg.cell_m,
        grid_offset_m,
        cfg.near_m,
        cfg.beyond_m,
    )
    return ray, cell


def classify_cells(
    code_hit: Int64[np.ndarray, " A"],
    code_pass: Int64[np.ndarray, " B"],
    n_cells: int,
    n_bins: int,
    cfg: MotionConfig,
) -> tuple[
    Int64[np.ndarray, " C"],
    Int64[np.ndarray, " C"],
    Int64[np.ndarray, " C"],
    Bool[np.ndarray, " C"],
]:
    """Bin classes and the rule of sec:motion-check.

    Args:
        code_hit: cell * n_bins + bin of every counted return (h).
        code_pass: the same of every counted pass (p).
        n_cells: C.
        n_bins: time bins.
        cfg: thresholds.

    Returns:
        Occupied, empty and mixed bins per cell, and whether the cell is moving.
    """
    codes, inv = np.unique(np.r_[code_hit, code_pass], return_inverse=True)
    n_hit = code_hit.shape[0]
    h = np.bincount(inv[:n_hit], minlength=codes.shape[0])
    p = np.bincount(inv[n_hit:], minlength=codes.shape[0])
    classified = h + p >= cfg.min_count
    occupied = classified & (h >= cfg.occupied_ratio * p)
    empty = classified & (h == 0) & (p >= cfg.empty_passes)
    mixed = classified & ~occupied & ~empty
    cell = codes // n_bins
    n_occ, n_empty, n_mixed = (
        np.bincount(cell[m], minlength=n_cells).astype(np.int64) for m in (occupied, empty, mixed)
    )
    total = n_occ + n_empty + n_mixed
    moving = (n_occ > 0) & (n_empty > 0) & (n_mixed < cfg.max_mixed_fraction * total)
    return n_occ, n_empty, n_mixed, moving


def motion_check(
    rays: Rays,
    t_ns: Int64[np.ndarray, " N"],
    non_planar: Bool[np.ndarray, " N"],
    ray_index: Int64[np.ndarray, " R"],
    cfg: MotionConfig,
    grid_offset_m: float,
) -> MotionResult:
    """Find the non-planar returns of moving objects (sec:motion-check).

    Args:
        rays: all returns placed in W with the final state.
        t_ns: their times (ns); bins of tau are counted from the first.
        non_planar: returns labelled non-planar.
        ray_index: the ray subsample of sec:fs-votes, without misplaced segments.
        cfg: cell size, time bin and thresholds.
        grid_offset_m: the root grid's offset (m).
    """
    n = int(rays.r.shape[0])
    if not non_planar.any() or ray_index.shape[0] == 0:
        zero = np.zeros(0, dtype=np.int64)
        return MotionResult(np.zeros(n, dtype=bool), 0, 0, zero, zero, zero)
    cells = build_cells(rays.x, non_planar, cfg.cell_m, grid_offset_m)
    time_bin = (t_ns[ray_index] - t_ns.min()) // round(cfg.bin_s * 1e9)
    n_bins = int(time_bin.max()) + 1

    key = voxel_keys(rays.x[ray_index] - grid_offset_m, cfg.cell_m)
    at = np.minimum(np.searchsorted(cells.key, key), cells.n - 1)
    ends = cells.key[at] == key
    sub = Rays(rays.x[ray_index], rays.o[ray_index], rays.u[ray_index], rays.r[ray_index])
    ray, cell = cell_passes(cells, sub, cfg, grid_offset_m)
    occupied, empty, mixed, moving = classify_cells(
        at[ends] * n_bins + time_bin[ends],
        cell * n_bins + time_bin[ray],
        cells.n,
        n_bins,
        cfg,
    )
    out = np.zeros(n, dtype=bool)
    out[cells.point[np.repeat(moving, np.diff(cells.start))]] = True
    return MotionResult(out, cells.n, int(np.count_nonzero(moving)), occupied, empty, mixed)
