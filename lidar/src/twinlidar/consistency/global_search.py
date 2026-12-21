"""Gravity-aware 4-DoF global registration (sec:hypotheses, eq:4dof).

Clouds are expressed in gravity-aligned frames G (+z up), so the relative pose is a yaw
psi and a translation t: q = R_z(psi) p + t (eq:4dof). Correspondences come from FPFH
features (Open3D) on 0.2 m clouds; a gravity pre-filter keeps pairs compatible with
many others; a two-point RANSAC with truncated least-squares scoring finds the yaw and
translation; the best distinct solutions are returned for GICP refinement. When none is
accepted, the caller retries with the widened correspondences (k nearest neighbours,
larger draw cap).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar import _libs
from twinlidar.consistency.config import GlobalSearchConfig
from twinlidar.consistency.registration import voxel_centroids

_COMPAT_ENTRIES: int = 20_000_000  # entries per block of the pairwise compatibility test
_DRAW_BATCH: int = 256  # RANSAC hypotheses scored per batch


@dataclass(frozen=True)
class FeatureCloud:
    """A 0.2 m cloud in a gravity-aligned frame with its FPFH features.

    Attributes:
        points: voxel centroids (m, frame G), shape (N, 3).
        features: FPFH descriptors, shape (N, 33).
    """

    points: Float64[np.ndarray, "N 3"]
    features: Float64[np.ndarray, "N 33"]


def feature_cloud(x_g: np.ndarray, voxel_m: float, cfg: GlobalSearchConfig) -> FeatureCloud:
    """Downsample to ``voxel_m`` and compute FPFH (normals oriented towards the origin
    of G, the sensor position at the anchor)."""
    o3d = _libs.open3d()
    pts = voxel_centroids(x_g, voxel_m)
    if pts.shape[0] < 10:
        return FeatureCloud(pts, np.zeros((pts.shape[0], 33)))
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(cfg.fpfh_normal_radius_m, cfg.fpfh_normal_max_nn)
    )
    pcd.orient_normals_towards_camera_location(np.zeros(3))
    f = o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(cfg.fpfh_feature_radius_m, cfg.fpfh_feature_max_nn),
    )
    return FeatureCloud(pts, np.asarray(f.data, dtype=np.float64).T.copy())


def correspondences(
    src: FeatureCloud, dst: FeatureCloud, k: int
) -> tuple[Int64[np.ndarray, " K"], Int64[np.ndarray, " K"]]:
    """Index pairs (source, target) matched in feature space.

    k = 1: mutual nearest neighbours. k > 1 (widened retry): the k nearest target
    features of each source point and the k nearest source features of each target
    point, deduplicated.
    """
    if src.points.shape[0] == 0 or dst.points.shape[0] == 0:
        e = np.zeros(0, dtype=np.int64)
        return e, e
    sp = _libs.spatial()
    t_dst = sp.cKDTree(dst.features)
    t_src = sp.cKDTree(src.features)
    if k <= 1:
        _, fwd = t_dst.query(src.features, k=1)
        _, bwd = t_src.query(dst.features, k=1)
        fwd = np.asarray(fwd, dtype=np.int64)
        bwd = np.asarray(bwd, dtype=np.int64)
        i = np.arange(src.points.shape[0], dtype=np.int64)
        mutual = bwd[fwd] == i
        return i[mutual], fwd[mutual]
    kk_d = min(k, dst.points.shape[0])
    kk_s = min(k, src.points.shape[0])
    _, fwd = t_dst.query(src.features, k=kk_d)
    _, bwd = t_src.query(dst.features, k=kk_s)
    fwd = np.asarray(fwd, dtype=np.int64).reshape(src.points.shape[0], kk_d)
    bwd = np.asarray(bwd, dtype=np.int64).reshape(dst.points.shape[0], kk_s)
    n_src, n_dst = int(src.points.shape[0]), int(dst.points.shape[0])
    a = np.concatenate([np.repeat(np.arange(n_src, dtype=np.int64), kk_d), bwd.ravel()])
    b = np.concatenate([fwd.ravel(), np.repeat(np.arange(n_dst, dtype=np.int64), kk_s)])
    pairs = np.unique(np.c_[a, b], axis=0)
    return pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)


def gravity_prefilter(
    p: Float64[np.ndarray, "K 3"], q: Float64[np.ndarray, "K 3"], tau_z: float, tau_d: float
) -> np.ndarray:
    """Keep pairs compatible with at least half as many pairs as the best one
    (sec:hypotheses, Gravity pre-filter).

    Pairs k, l are compatible when their height differences and their distances agree:
    |dz_q - dz_p| < tau_z and | |q_l - q_k| - |p_l - p_k| | < tau_d.
    """
    n = p.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    count = np.zeros(n, dtype=np.int64)
    rows = max(16, _COMPAT_ENTRIES // n)
    for a in range(0, n, rows):
        pa, qa = p[a : a + rows], q[a : a + rows]
        dz = np.abs((qa[:, None, 2] - q[None, :, 2]) - (pa[:, None, 2] - p[None, :, 2]))
        dd = np.abs(
            np.linalg.norm(qa[:, None, :] - q[None, :, :], axis=2)
            - np.linalg.norm(pa[:, None, :] - p[None, :, :], axis=2)
        )
        count[a : a + rows] = np.count_nonzero((dz < tau_z) & (dd < tau_d), axis=1)
    return count >= 0.5 * count.max()


def two_point_solve(
    p_k: np.ndarray, p_l: np.ndarray, q_k: np.ndarray, q_l: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Yaw and translation from two correspondences (vectorised over samples).

    psi = atan2(a_x b_y - a_y b_x, a_x b_x + a_y b_y) with a, b the horizontal parts of
    p_l - p_k and q_l - q_k; t = ((q_k + q_l) - R_z(psi)(p_k + p_l)) / 2.

    Returns:
        psi (rad), shape (B,); t (m), shape (B, 3).
    """
    a = p_l - p_k
    b = q_l - q_k
    psi = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])
    sp = p_k + p_l
    rot = np.c_[
        np.cos(psi) * sp[:, 0] - np.sin(psi) * sp[:, 1],
        np.sin(psi) * sp[:, 0] + np.cos(psi) * sp[:, 1],
        sp[:, 2],
    ]
    return psi, 0.5 * ((q_k + q_l) - rot)


def _residuals(psi: np.ndarray, t: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """|q - R_z(psi) p - t| for B hypotheses and K pairs, shape (B, K)."""
    c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]
    rx = c * p[None, :, 0] - s * p[None, :, 1] + t[:, None, 0]
    ry = s * p[None, :, 0] + c * p[None, :, 1] + t[:, None, 1]
    rz = p[None, :, 2] + t[:, None, 2]
    return np.sqrt(
        (q[None, :, 0] - rx) ** 2 + (q[None, :, 1] - ry) ** 2 + (q[None, :, 2] - rz) ** 2
    )


def fit_4dof(p: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray]:
    """Least-squares yaw and translation of q = R_z(psi) p + t (closed form)."""
    mp, mq = p.mean(axis=0), q.mean(axis=0)
    a, b = p - mp, q - mq
    sxx = float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
    sxy = float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    psi = math.atan2(sxy, sxx)
    c, s = math.cos(psi), math.sin(psi)
    t = mq - np.array([c * mp[0] - s * mp[1], s * mp[0] + c * mp[1], mp[2]])
    return psi, t


@dataclass(frozen=True)
class Solution4:
    """A 4-DoF hypothesis T_GtGs: yaw psi (rad), translation t (m), its inlier count."""

    psi: float
    t: Float64[np.ndarray, "3"]
    inliers: int

    def matrix(self) -> Float64[np.ndarray, "4 4"]:
        c, s = math.cos(self.psi), math.sin(self.psi)
        m = np.eye(4)
        m[:2, :2] = [[c, -s], [s, c]]
        m[:3, 3] = self.t
        return m


def _distinct(a: Solution4, b: Solution4, cfg: GlobalSearchConfig) -> bool:
    dpsi = abs(math.remainder(a.psi - b.psi, 2.0 * math.pi))
    return (
        dpsi > math.radians(cfg.distinct_yaw_deg)
        or float(np.linalg.norm(a.t - b.t)) > cfg.distinct_m
    )


def ransac_4dof(
    p: Float64[np.ndarray, "K 3"],
    q: Float64[np.ndarray, "K 3"],
    cfg: GlobalSearchConfig,
    max_draws: int,
    rng: np.random.Generator,
) -> list[Solution4]:
    """Two-point RANSAC with TLS scoring and adaptive stopping; the best distinct
    solutions, each re-estimated from its inliers (sec:hypotheses, steps 3-5)."""
    n = p.shape[0]
    if n < 2:
        return []
    log_fail = math.log(1.0 - cfg.confidence)
    need = max_draws
    drawn = 0
    psis: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    best = 0
    while drawn < min(need, max_draws):
        b = min(_DRAW_BATCH, max_draws - drawn)
        ka = rng.integers(0, n, b)
        kb = rng.integers(0, n, b)
        drawn += b
        sep = np.hypot(p[kb, 0] - p[ka, 0], p[kb, 1] - p[ka, 1])
        ok = (ka != kb) & (sep >= cfg.min_separation_m)
        if not np.any(ok):
            continue
        psi, t = two_point_solve(p[ka[ok]], p[kb[ok]], q[ka[ok]], q[kb[ok]])
        sc = np.count_nonzero(_residuals(psi, t, p, q) < cfg.inlier_m, axis=1)
        psis.append(psi)
        ts.append(t)
        scores.append(sc)
        best = max(best, int(sc.max()))
        w = best / n
        if 0.0 < w < 1.0:
            need = math.ceil(log_fail / math.log(1.0 - w * w))
        elif w >= 1.0:
            need = drawn
    if not scores:
        return []
    all_psi, all_t, all_sc = np.concatenate(psis), np.concatenate(ts), np.concatenate(scores)
    order = np.argsort(-all_sc, kind="stable")
    chosen: list[Solution4] = []
    for i in order.tolist():
        if all_sc[i] < 2 or len(chosen) == cfg.keep:
            break
        raw = Solution4(float(all_psi[i]), all_t[i], int(all_sc[i]))
        if not all(_distinct(raw, c, cfg) for c in chosen):
            continue
        inl = _residuals(all_psi[i : i + 1], all_t[i : i + 1], p, q)[0] < cfg.inlier_m
        psi_f, t_f = fit_4dof(p[inl], q[inl])
        ref = _residuals(np.array([psi_f]), t_f[None], p, q)[0] < cfg.inlier_m
        sol = Solution4(psi_f, t_f, int(np.count_nonzero(ref)))
        if all(_distinct(sol, c, cfg) for c in chosen):
            chosen.append(sol)
    return chosen


def search_4dof(
    src: FeatureCloud,
    dst: FeatureCloud,
    cfg: GlobalSearchConfig,
    rng: np.random.Generator,
    widened: bool = False,
) -> list[Solution4]:
    """Best distinct 4-DoF solutions T_GdstGsrc (normal search, or the widened retry)."""
    k = cfg.retry_k if widened else 1
    draws = cfg.retry_max_draws if widened else cfg.max_draws
    i, j = correspondences(src, dst, k)
    if i.shape[0] < 2:
        return []
    p, q = src.points[i], dst.points[j]
    if widened:  # the widened retry runs without the pre-filter (sec:hypotheses)
        return ransac_4dof(p, q, cfg, draws, rng)
    keep = gravity_prefilter(p, q, cfg.tau_z_m, cfg.tau_d_m)
    return ransac_4dof(p[keep], q[keep], cfg, draws, rng)
