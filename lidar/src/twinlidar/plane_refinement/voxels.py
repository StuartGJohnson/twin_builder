"""Adaptive voxel map and its plane fits (sec:adaptive-voxels, eq:planarity, eq:weighted-cov).

Returns placed in W are binned into root voxels of edge s_0. A voxel is planar when it
passes eq:planarity; otherwise it is split into eight children, down to s_0 / 2^3. The
planar voxels are the *leaves* of the map. This module is the NumPy reference; the C++
port ``_core.build_leaves`` is checked against it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar import _libs
from twinlidar.init.voxel_map import voxel_keys
from twinlidar.plane_refinement.config import VoxelsConfig


@dataclass(frozen=True)
class NoiseModel:
    """sigma_r (m) and sigma_perp (rad) of eq:point-cov."""

    sigma_r_m: float
    sigma_perp_rad: float


@dataclass(frozen=True)
class Rays:
    """Returns placed in W with their rays.

    Attributes:
        x: returns x_W (m), shape (N, 3).
        o: ray origins o_W (m), shape (N, 3).
        u: unit ray directions u_W, shape (N, 3).
        r: ranges (m), shape (N,).
    """

    x: Float64[np.ndarray, "N 3"]
    o: Float64[np.ndarray, "N 3"]
    u: Float64[np.ndarray, "N 3"]
    r: Float64[np.ndarray, " N"]


@dataclass(frozen=True)
class PlaneMap:
    """The planar leaves of the adaptive voxel map, and each return's leaf.

    Attributes:
        root_m: root voxel size s_0 (m).
        lo: lowest corner of each leaf (m, W), shape (V, 3).
        size: leaf edge s_v (m), shape (V,).
        centre: weighted centroid x_bar_v (m, W), shape (V, 3).
        normal: unit normal n_v (eigenvector of lambda_min), sign arbitrary, shape (V, 3).
        lam: eigenvalues of A_v / W_v, ascending (m^2), shape (V, 3).
        n: returns in the leaf, shape (V,).
        weight: W_v = sum of w_i (1/m^2), shape (V,).
        leaf: leaf index of each return, or -1 (non-planar or not used), shape (N,).
    """

    root_m: float
    lo: Float64[np.ndarray, "V 3"]
    size: Float64[np.ndarray, " V"]
    centre: Float64[np.ndarray, "V 3"]
    normal: Float64[np.ndarray, "V 3"]
    lam: Float64[np.ndarray, "V 3"]
    n: Int64[np.ndarray, " V"]
    weight: Float64[np.ndarray, " V"]
    leaf: Int64[np.ndarray, " N"]

    @property
    def n_leaves(self) -> int:
        return int(self.n.shape[0])

    @property
    def cost(self) -> Float64[np.ndarray, " V"]:
        """e_v = lambda_min(A_v), eq:evm (dimensionless)."""
        return self.lam[:, 0] * self.weight

    @property
    def rms(self) -> Float64[np.ndarray, " V"]:
        """Surface thickness sqrt(e_v / W_v) (m), Chapter 11."""
        return np.sqrt(self.lam[:, 0])

    @property
    def expected_rms(self) -> Float64[np.ndarray, " V"]:
        """RMS (m) the noise model predicts: E[e_v] = n_v - 3 for a plane fitted to n_v
        returns whose variances are 1 / w_i."""
        return np.sqrt((self.n - 3.0) / self.weight)

    @property
    def pooled_rms(self) -> float:
        """Pooled normalised RMS of the map, eq:pooled-rms: 1 if residuals are pure noise."""
        return float(np.sqrt(self.cost.sum() / (self.n - 3).sum()))


def normal_variance(
    normal: Float64[np.ndarray, "N 3"],
    u: Float64[np.ndarray, "N 3"],
    r: Float64[np.ndarray, " N"],
    noise: NoiseModel,
) -> Float64[np.ndarray, " N"]:
    """sigma_n^2 (m^2) of eq:normal-variance; ``normal`` and ``u`` in one frame."""
    cos2 = np.clip(np.einsum("ni,ni->n", normal, u) ** 2, 0.0, 1.0)
    return noise.sigma_r_m**2 * cos2 + (noise.sigma_perp_rad * r) ** 2 * (1.0 - cos2)


def weighted_pca(
    x: Float64[np.ndarray, "N 3"],
    group: Int64[np.ndarray, " N"],
    w: Float64[np.ndarray, " N"],
    n_groups: int,
) -> tuple[
    Float64[np.ndarray, " G"],
    Float64[np.ndarray, "G 3"],
    Float64[np.ndarray, "G 3"],
    Float64[np.ndarray, "G 3 3"],
]:
    """Per group: W, centroid, eigenvalues of A / W (ascending) and eigenvectors (columns),
    eq:weighted-cov."""
    ws = np.bincount(group, w, n_groups)
    c = np.stack([np.bincount(group, w * x[:, a], n_groups) for a in range(3)], axis=-1)
    c /= ws[:, None]
    d = x - c[group]
    cov = np.empty((n_groups, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            cov[:, a, b] = cov[:, b, a] = np.bincount(group, w * d[:, a] * d[:, b], n_groups) / ws
    lam, vec = np.linalg.eigh(cov)
    return ws, c, np.maximum(lam, 0.0), vec


def build_leaves_numpy(
    rays: Rays,
    use: Bool[np.ndarray, " N"],
    root_m: float,
    cfg: VoxelsConfig,
    noise: NoiseModel,
) -> PlaneMap:
    """NumPy reference of :func:`build_leaves`."""
    leaf = np.full(rays.x.shape[0], -1, dtype=np.int64)
    act: Int64[np.ndarray, " A"] = np.flatnonzero(use).astype(np.int64)
    cols: list[tuple[np.ndarray, ...]] = []
    n_leaves = 0
    for level in range(cfg.subdivisions + 1):
        s = root_m / 2**level
        x = rays.x[act] - cfg.grid_offset_m
        _, first, inv, cnt = np.unique(
            voxel_keys(x, s), return_index=True, return_inverse=True, return_counts=True
        )
        inv = inv.ravel()
        # Too few returns: neither the voxel nor any child can be planar.
        enough = cnt >= cfg.min_points
        remap = np.cumsum(enough) - 1
        keep = enough[inv]
        act, inv, first, cnt = act[keep], remap[inv[keep]], first[enough], cnt[enough]
        g = int(cnt.shape[0])
        if g == 0:
            break
        lo = np.floor(x[first] / s) * s + cfg.grid_offset_m
        u, r = rays.u[act], rays.r[act]
        # Weights need a normal: an unweighted fit gives the voxel's current normal.
        off = 0.5 * s + lo
        xa = rays.x[act] - off[inv]
        _, _, _, vec = weighted_pca(xa, inv, np.ones_like(r), g)
        s2 = normal_variance(vec[inv, :, 0], u, r, noise)
        w: Float64[np.ndarray, " N"] = 1.0 / s2
        ws, c, lam, vec = weighted_pca(xa, inv, w, g)
        s2 = normal_variance(vec[inv, :, 0], u, r, noise)
        mean_sigma = np.bincount(inv, np.sqrt(s2), g) / cnt
        planar = (np.sqrt(lam[:, 0]) < cfg.kappa * mean_sigma) & (
            lam[:, 1] > (cfg.min_extent_fraction * s) ** 2
        )
        rank = np.cumsum(planar) - 1 + n_leaves
        on = planar[inv]
        leaf[act[on]] = rank[inv[on]]
        m = int(np.count_nonzero(planar))
        cols.append(
            (
                lo[planar],
                np.full(m, s),
                (c + off)[planar],
                vec[planar, :, 0],
                lam[planar],
                cnt[planar],
                ws[planar],
            )
        )
        n_leaves += m
        act = act[~on]
    if not cols:
        z = np.zeros((0, 3))
        e = np.zeros(0)
        return PlaneMap(root_m, z, e, z, z, z, np.zeros(0, dtype=np.int64), e, leaf)
    lo, size, centre, normal, lam, n, weight = (np.concatenate(c) for c in zip(*cols, strict=True))
    return PlaneMap(root_m, lo, size, centre, normal, lam, n.astype(np.int64), weight, leaf)


def build_leaves(
    rays: Rays,
    use: Bool[np.ndarray, " N"],
    root_m: float,
    cfg: VoxelsConfig,
    noise: NoiseModel,
) -> PlaneMap:
    """Planar leaves of the adaptive voxel map of the returns ``use`` (sec:adaptive-voxels).

    The weights w_i = 1 / sigma_n,i^2 (eq:normal-variance) use the normal of an unweighted
    fit of the same voxel. Uses the C++ port when it is built.

    Args:
        rays: returns placed with the current spline.
        use: returns to insert; the others get leaf -1.
        root_m: root voxel size s_0 (m).
        cfg: planarity thresholds and subdivisions.
        noise: per-return noise model.
    """
    core = _libs.core()
    if core is None:
        return build_leaves_numpy(rays, use, root_m, cfg, noise)
    lo, size, centre, normal, lam, n, weight, leaf = core.build_leaves(
        rays.x,
        rays.u,
        rays.r,
        use,
        root_m,
        cfg.subdivisions,
        cfg.min_points,
        cfg.kappa,
        cfg.min_extent_fraction,
        cfg.grid_offset_m,
        noise.sigma_r_m,
        noise.sigma_perp_rad,
    )
    return PlaneMap(root_m, lo, size, centre, normal, lam, n, weight, leaf)
