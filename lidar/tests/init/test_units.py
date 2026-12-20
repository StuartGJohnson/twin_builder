"""Unit tests of the initialiser's building blocks (spec Chapter 5)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from twinlidar.conventions import GRAVITY, so3_exp
from twinlidar.init.config import load_init_config
from twinlidar.init.odometry import WindowRecord, suspect_flags
from twinlidar.init.voxel_map import VoxelMap, voxel_keys
from twinlidar.init.window import huber_sqrt, integrate_imu, normal_sigma2, subsample


def _plane_points(
    rng: np.random.Generator, n: int, normal: np.ndarray, centre: np.ndarray, noise: float
) -> np.ndarray:
    a = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    u = rng.uniform(-0.15, 0.15, (n, 2))  # stays inside a 0.5 m voxel when tilted
    return centre + u[:, :1] * a + u[:, 1:] * b + rng.normal(scale=noise, size=(n, 1)) * normal


# --- voxel map (sec:init-map, eq:init-planarity) ------------------------------------


def test_voxel_keys_distinguish_neighbours_and_negatives() -> None:
    x = np.array(
        [
            [0.1, 0.1, 0.1],
            [-0.1, 0.1, 0.1],
            [0.1, -0.1, 0.1],
            [0.1, 0.1, -0.1],
            [0.6, 0.1, 0.1],
            [0.4, 0.4, 0.4],
        ]
    )
    k = voxel_keys(x, 0.5)
    assert np.unique(k[:5]).shape[0] == 5
    assert k[0] == k[5]
    with pytest.raises(ValueError, match="outside"):
        voxel_keys(np.array([[1e6, 0.0, 0.0]]), 0.5)


def test_plane_fit_recovers_normal_and_centre() -> None:
    cfg = load_init_config().map
    rng = np.random.default_rng(0)
    n_true = np.array([0.2, -0.3, 0.9])
    n_true /= np.linalg.norm(n_true)
    c = np.array([1.25, -0.75, 2.25])
    m = VoxelMap(cfg)
    # Two inserts: the statistics accumulate.
    x1 = _plane_points(rng, 200, n_true, c, 0.002)
    x2 = _plane_points(rng, 200, n_true, c, 0.002)
    m.insert(x1)
    m.insert(x2)
    ok, n, centre = m.planes_at(c[None])
    assert ok[0]
    assert abs(float(n[0] @ n_true)) > 1 - 1e-4
    np.testing.assert_allclose(centre[0], np.r_[x1, x2].mean(axis=0), atol=1e-12)
    assert abs(float((centre[0] - c) @ n_true)) < 1e-3
    assert m.n_voxels >= 1


def test_planarity_rejects_thick_line_and_sparse_voxels() -> None:
    cfg = load_init_config().map
    rng = np.random.default_rng(1)
    centre = np.array([0.25, 0.25, 0.25])
    m = VoxelMap(cfg)
    thick = centre + rng.uniform(-0.2, 0.2, (300, 3))  # sqrt(lambda0) ~ 0.115 > 0.03
    m.insert(thick)
    assert not m.planes_at(centre[None])[0][0]
    m2 = VoxelMap(cfg)
    line = centre + np.c_[rng.uniform(-0.2, 0.2, 300), np.zeros((300, 2))]  # lambda1 = 0
    m2.insert(line)
    assert not m2.planes_at(centre[None])[0][0]
    m3 = VoxelMap(cfg)
    m3.insert(_plane_points(rng, cfg.min_points - 1, np.array([0.0, 0.0, 1.0]), centre, 0.0))
    assert not m3.planes_at(centre[None])[0][0]
    m3.insert(_plane_points(rng, 1, np.array([0.0, 0.0, 1.0]), centre, 0.0))
    assert m3.planes_at(centre[None])[0][0]


def test_empty_map_and_unknown_voxels_have_no_plane() -> None:
    m = VoxelMap(load_init_config().map)
    ok, _, _ = m.planes_at(np.zeros((3, 3)))
    assert not ok.any()
    m.insert(
        _plane_points(
            np.random.default_rng(2),
            100,
            np.array([0.0, 0.0, 1.0]),
            np.array([0.25, 0.25, 0.25]),
            0.0,
        )
    )
    ok, _, _ = m.planes_at(np.array([[5.0, 5.0, 5.0], [0.25, 0.25, 0.25]]))
    np.testing.assert_array_equal(ok, [False, True])


# --- window helpers (sec:window-step) ------------------------------------------------


def test_huber_sqrt_squares_to_huber_cost_and_has_correct_slope() -> None:
    c = 2.0
    e = np.linspace(-7.0, 7.0, 1001)
    r, dr = huber_sqrt(e, c)
    rho = np.where(np.abs(e) <= c, 0.5 * e * e, c * np.abs(e) - 0.5 * c * c)
    np.testing.assert_allclose(0.5 * r * r, rho, rtol=1e-12, atol=1e-15)
    assert np.all(np.sign(r) == np.sign(e))
    h = 1e-6
    num = (huber_sqrt(e + h, c)[0] - huber_sqrt(e - h, c)[0]) / (2 * h)
    away = np.abs(np.abs(e) - c) > 1e-3
    np.testing.assert_allclose(dr[away], num[away], rtol=1e-6)


def test_normal_sigma2_follows_eq_normal_variance() -> None:
    x = np.array([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
    n = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    s2 = normal_sigma2(x, n, 0.01, 1.5e-3)
    cos2 = np.array([1.0, 0.0, 0.64])
    rng = np.array([10.0, 10.0, 5.0])
    np.testing.assert_allclose(s2, 1e-4 * cos2 + (1.5e-3 * rng) ** 2 * (1 - cos2), rtol=1e-12)


def test_subsample_keeps_one_return_per_cell_and_interval() -> None:
    rng = np.random.default_rng(3)
    n = 5000
    t = np.sort(rng.integers(0, 200_000_000, n)).astype(np.int64)
    x = rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32)
    idx = subsample(t, x, 0, 50_000_000, 0.1, np.random.default_rng(4))
    assert np.all(np.diff(idx) > 0)
    cell = np.floor(x[idx].astype(np.float64) / 0.1).astype(np.int64)
    key = np.c_[t[idx] // 50_000_000, cell]
    assert np.unique(key, axis=0).shape[0] == idx.shape[0]
    # Every occupied (interval, cell) is represented.
    all_key = np.c_[t // 50_000_000, np.floor(x.astype(np.float64) / 0.1).astype(np.int64)]
    assert np.unique(all_key, axis=0).shape[0] == idx.shape[0]
    again = subsample(t, x, 0, 50_000_000, 0.1, np.random.default_rng(4))
    np.testing.assert_array_equal(idx, again)
    assert subsample(t[:0], x[:0], 0, 50_000_000, 0.1, np.random.default_rng(4)).shape == (0,)


def test_integrate_imu_constant_rate_and_acceleration() -> None:
    """Constant body rate and world acceleration: rotation exact, position to O(dt)."""
    w = np.array([0.1, -0.2, 0.3])
    a_w = np.array([0.5, -0.2, 0.1])
    f_s = 250.0
    t = (np.arange(0, 501) * (1e9 / f_s)).astype(np.int64)
    ts = t * 1e-9
    r = so3_exp(ts[:, None] * w)
    g_w = np.array([0.0, 0.0, -GRAVITY])
    acc = np.einsum("nji,j->ni", r, a_w - g_w)  # f = R^T (a - g)
    gyro = np.tile(w, (t.shape[0], 1))
    bg, ba = np.array([0.01, 0.0, -0.02]), np.array([0.05, -0.03, 0.02])
    v0 = np.array([0.3, 0.0, -0.1])
    q = np.array([0, 400_000_000, 2_000_000_000], dtype=np.int64)
    out_r, out_p = integrate_imu(
        np.eye(3), v0, np.zeros(3), 0, t, gyro + bg, acc + ba, bg, ba, GRAVITY, q
    )
    qs = q * 1e-9
    np.testing.assert_allclose(out_r, so3_exp(qs[:, None] * w), atol=1e-12)
    expect = v0 * qs[:, None] + 0.5 * a_w * qs[:, None] ** 2
    # Zero-order hold of the body-frame specific force: error O(|w| dt) of |f| t^2.
    np.testing.assert_allclose(out_p, expect, atol=0.02)
    np.testing.assert_allclose(out_p[0], 0.0)


# --- quality flags (sec:window-quality) ---------------------------------------------


def _record(i: int, **kw: float) -> WindowRecord:
    base = {
        "step": i,
        "t0_ns": 0,
        "t1_ns": 1,
        "n_selected": 1000,
        "n_inliers": 900,
        "inlier_fraction": 0.9,
        "point_rms": 0.7,
        "imu_rms": 1.0,
        "degeneracy": 100.0,
        "jump_m": 0.01,
        "jump_deg": 0.1,
        "masked_fraction": 0.0,
        "iterations": 5,
    }
    base.update(kw)
    return WindowRecord(**base)  # pyright: ignore[reportArgumentType]


def test_suspect_flags_follow_thresholds() -> None:
    q = load_init_config().quality
    recs = [_record(i) for i in range(10)]
    recs[1] = replace(recs[1], inlier_fraction=0.49)
    recs[2] = replace(recs[2], point_rms=2.01)
    recs[3] = replace(recs[3], degeneracy=4.9)  # ratio 0.049 to median 100
    recs[4] = replace(recs[4], jump_m=0.11)
    recs[5] = replace(recs[5], jump_deg=2.1)
    recs[6] = replace(recs[6], degeneracy=5.1, inlier_fraction=0.5, point_rms=2.0)
    ratio, sus = suspect_flags(recs, q)
    np.testing.assert_allclose(ratio[3], 0.049)
    np.testing.assert_array_equal(sus, [False, True, True, True, True, True] + [False] * 4)
