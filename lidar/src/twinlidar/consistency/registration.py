"""Pairwise GICP registration, acceptance test and edge information (sec:hypotheses).

Clouds are downsampled to voxel centroids (deterministic) and registered with
``small_gicp``'s GICP. Its Gauss-Newton Hessian H is in the right-perturbation tangent
[phi; rho] of T_target_source, the same as GTSAM's Pose3 (checked in the tests), so it
serves directly as the information of a between factor once scaled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from jaxtyping import Float32, Float64, Int64

from twinlidar import _libs
from twinlidar.consistency.config import RegistrationConfig
from twinlidar.conventions import se3_inverse
from twinlidar.init.voxel_map import voxel_keys


def voxel_centroids(
    x: Float32[np.ndarray, "N 3"] | Float64[np.ndarray, "N 3"], voxel_m: float
) -> Float64[np.ndarray, "M 3"]:
    """Centroid of the points in each occupied voxel (m), in key order (deterministic)."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] == 0:
        return np.zeros((0, 3))
    _, inv, cnt = np.unique(voxel_keys(x, voxel_m), return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.stack([np.bincount(inv, x[:, c]) for c in range(3)], axis=-1)
    return out / cnt[:, None]


@dataclass(frozen=True)
class GicpCloud:
    """A downsampled cloud prepared for GICP.

    Attributes:
        points: voxel centroids (m), shape (N, 3).
        normals: unit normals, shape (N, 3).
        cloud: small_gicp PointCloud with covariances.
        tree: small_gicp KdTree over ``cloud``.
        occupied: sorted keys of the 0.5 m-style overlap voxels of ``points``.
        overlap_voxel_m: edge of the ``occupied`` voxels (m).
    """

    points: Float64[np.ndarray, "N 3"]
    normals: Float64[np.ndarray, "N 3"]
    cloud: Any  # Any: small_gicp.PointCloud (untyped extension)
    tree: Any  # Any: small_gicp.KdTree (untyped extension)
    occupied: np.ndarray
    overlap_voxel_m: float

    @property
    def size(self) -> int:
        return int(self.points.shape[0])


def prepare_cloud(
    x: Float32[np.ndarray, "N 3"] | Float64[np.ndarray, "N 3"],
    voxel_m: float,
    neighbours: int,
    overlap_voxel_m: float,
    max_points: int,
    seed: int | list[int],
) -> GicpCloud:
    """Downsample to ``voxel_m`` centroids, cap the count, estimate normals and covariances.

    Args:
        x: points (m), shape (N, 3), in the cloud's own frame.
        voxel_m: centroid voxel edge (m).
        neighbours: neighbours for the GICP covariances.
        overlap_voxel_m: edge of the ``occupied`` voxels (m).
        max_points: centroids kept, chosen at random without replacement when there are
            more (sec:hypotheses: the cap bounds the cost of volumetric clouds).
        seed: seed of the subsampling generator.
    """
    sg = _libs.small_gicp()
    pts = voxel_centroids(x, voxel_m)
    if pts.shape[0] > max_points:
        keep = np.sort(np.random.default_rng(seed).choice(pts.shape[0], max_points, replace=False))
        pts = pts[keep]
    cloud = sg.PointCloud(pts)
    tree = sg.KdTree(pts, num_threads=1)
    if pts.shape[0] >= 5:
        sg.estimate_normals_covariances(cloud, tree, num_neighbors=neighbours, num_threads=1)
        normals = np.asarray(cloud.normals())[:, :3].astype(np.float64)
    else:
        normals = np.zeros_like(pts)
    occ = np.unique(voxel_keys(pts, overlap_voxel_m)) if pts.shape[0] else np.zeros(0, np.int64)
    return GicpCloud(pts, normals, cloud, tree, occ, overlap_voxel_m)


@dataclass(frozen=True)
class Registration:
    """Result of registering a source cloud to a target cloud.

    Attributes:
        t_ts: T_target_source, shape (4, 4).
        hessian: GICP Gauss-Newton Hessian, [phi; rho] right perturbation, (6, 6).
        gicp_error: GICP cost at the solution (small_gicp's 0.5 sum of Mahalanobis^2).
        gicp_inliers: correspondences GICP used.
        n_overlap: source points inside the target's occupied overlap voxels.
        n_inliers: of those, points with a target neighbour within ``inlier_m``.
        inlier_fraction: n_inliers / n_overlap (0 when n_overlap is 0).
        rms_m: RMS point-to-plane distance of the inlier pairs (m).
        inlier_fraction_rev, rms_rev_m: the same with source and target swapped.
        accepted: passes the acceptance test of sec:hypotheses in both directions.
        converged: GICP converged.
    """

    t_ts: Float64[np.ndarray, "4 4"]
    hessian: Float64[np.ndarray, "6 6"]
    gicp_error: float
    gicp_inliers: int
    n_overlap: int
    n_inliers: int
    inlier_fraction: float
    rms_m: float
    inlier_fraction_rev: float
    rms_rev_m: float
    accepted: bool
    converged: bool


def evaluate_alignment(
    target: GicpCloud, source: GicpCloud, t_ts: Float64[np.ndarray, "4 4"], cfg: RegistrationConfig
) -> tuple[int, int, float]:
    """Acceptance statistics of sec:hypotheses at T_target_source.

    The inlier fraction is taken over the source points that land in the target's
    occupied 0.5 m voxels (sec:hypotheses, Implementation details): over all source points
    it would mostly measure overlap, which the candidate test already requires.

    Returns:
        (n_overlap, n_inliers, rms_m) with rms the RMS point-to-plane distance along the
        target normals over the inlier pairs.
    """
    q_all: Float64[np.ndarray, "N 3"] = source.points @ t_ts[:3, :3].T + t_ts[:3, 3]
    in_occ: np.ndarray = np.isin(voxel_keys(q_all, target.overlap_voxel_m), target.occupied)
    q: Float64[np.ndarray, "M 3"] = q_all[in_occ]
    if q.shape[0] == 0 or target.size == 0:
        return 0, 0, float("inf")
    dist, idx = _libs.spatial().cKDTree(target.points).query(q, k=1)
    d_nn: Float64[np.ndarray, " M"] = np.asarray(dist, dtype=np.float64)
    nn: Int64[np.ndarray, " M"] = np.asarray(idx, dtype=np.int64)
    inl = d_nn < cfg.inlier_m
    if not np.any(inl):
        return int(q.shape[0]), 0, float("inf")
    diff: Float64[np.ndarray, "K 3"] = q[inl] - target.points[nn[inl]]
    d_plane: Float64[np.ndarray, " K"] = np.einsum("ni,ni->n", target.normals[nn[inl]], diff)
    return int(q.shape[0]), int(np.count_nonzero(inl)), float(np.sqrt(np.mean(d_plane**2)))


def gicp(
    target: GicpCloud,
    source: GicpCloud,
    init_t_ts: Float64[np.ndarray, "4 4"],
    cfg: RegistrationConfig,
) -> Registration:
    """GICP of ``source`` onto ``target`` from ``init_t_ts``, with the acceptance test."""
    sg = _libs.small_gicp()
    if target.size < 5 or source.size < 5:
        return Registration(
            np.asarray(init_t_ts, dtype=np.float64),
            np.zeros((6, 6)),
            float("inf"),
            0,
            0,
            0,
            0.0,
            float("inf"),
            0.0,
            float("inf"),
            False,
            False,
        )
    r = sg.align(
        target.cloud,
        source.cloud,
        target.tree,
        init_T_target_source=np.asarray(init_t_ts, dtype=np.float64),
        registration_type="GICP",
        max_correspondence_distance=cfg.gicp_max_correspondence_m,
        num_threads=1,
        max_iterations=cfg.gicp_max_iterations,
    )
    t_ts = np.asarray(r.T_target_source, dtype=np.float64)
    # Acceptance in both directions (sec:hypotheses): one direction passes when the target
    # is space-filling noise, since every source point then has a close neighbour.
    n_ov, n_in, rms = evaluate_alignment(target, source, t_ts, cfg)
    frac = n_in / n_ov if n_ov else 0.0
    n_ov_r, n_in_r, rms_r = evaluate_alignment(source, target, se3_inverse(t_ts), cfg)
    frac_r = n_in_r / n_ov_r if n_ov_r else 0.0
    ok = all(
        f > cfg.min_inlier_fraction and r < cfg.max_rms_m for f, r in ((frac, rms), (frac_r, rms_r))
    )
    return Registration(
        t_ts,
        np.asarray(r.H, dtype=np.float64),
        float(r.error),
        int(r.num_inliers),
        n_ov,
        n_in,
        float(frac),
        rms,
        float(frac_r),
        rms_r,
        bool(ok),
        bool(r.converged),
    )


def edge_information(reg: Registration, cfg: RegistrationConfig) -> Float64[np.ndarray, "6 6"]:
    """Information of a loop edge from the GICP Hessian (sec:hypotheses).

    small_gicp's cost is E = 1/2 sum_k d_k^T Omega_k d_k with unit-free regularised
    covariances. If each 3-vector d_k had covariance (s Omega_k)^-1, the expected cost
    would be 3n/2, so s = 3n / (2E) puts the Hessian in physical units; ``info_scale``
    is kappa_info [A], which accounts for correlated neighbouring points and for the fixed
    in-segment motion (calibrated so that the normalised residual of a correct
    registration is about one).
    """
    n = max(reg.gicp_inliers, 1)
    e = max(reg.gicp_error, 1e-12)
    h = 0.5 * (reg.hessian + reg.hessian.T)
    return cfg.info_scale * (3.0 * n / (2.0 * e)) * h
