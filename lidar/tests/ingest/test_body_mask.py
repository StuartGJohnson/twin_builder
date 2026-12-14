"""Ingest body-mask tests, spec sec:body-mask and the label criteria of sec:eval-body.

The spec's defining test (sec:eval-body) runs the full pipeline on the Chapter 12
operator scene, with the second pass of sec:body-pass2. Until those stages exist,
these tests check the ingest mask alone on the simplified operator scene of
``body_scene`` (real L2 field of view, both standard mounts, at the ends of their
carrying-height ranges).
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from twinlidar.conventions import so3_exp, so3_log
from twinlidar.ingest.body_mask import BodyMask, compute_body_mask, gyro_rotations
from twinlidar.ingest.config import load_ingest_config

from . import body_scene as S

# Standard mounts of sec:synthetic at both ends of their carrying-height ranges.
MOUNT_CASES = [("dome_up", 1.0), ("dome_up", 1.4), ("tilted", 1.0), ("tilted", 1.6)]


@lru_cache(maxsize=8)
def _mask(mount: str, height_m: float, rig_mask: bool) -> BodyMask:
    """Body mask of the standard scene; rig mask = handle + on-axis mast, or empty."""
    sc = S.cached(mount, height_m)
    boxes = (S.handle_box(sc.r_rl), S.axis_mast_box(sc.r_rl)) if rig_mask else ()
    cfg = replace(load_ingest_config().body_mask, rig_boxes=boxes)
    return compute_body_mask(sc.pt_t_ns, sc.xyz, sc.imu_t_ns, sc.gyro, sc.gyro_bias, np.eye(3), cfg)


def test_gyro_rotation_integration() -> None:
    t = np.arange(0.0, 5.0, 0.004)
    r = S.rig_rotation(t, True)
    omega = so3_log(np.swapaxes(r[:-1], 1, 2) @ r[1:]) / 0.004
    rot = gyro_rotations(np.rint(t * 1e9).astype(np.int64), np.r_[omega, omega[-1:]], np.zeros(3))
    err = so3_log(np.swapaxes(rot, 1, 2) @ (r[0].T @ r))
    assert np.max(np.linalg.norm(err, axis=1)) < 1e-9


def test_scene_respects_field_of_view() -> None:
    """sec:synthetic: rays only within the measured L2 elevation range in L."""
    sc = S.render("tilted", 1.0, duration_s=2.0, rate_hz=20_000.0)
    elev = np.degrees(np.arcsin(sc.xyz[:, 2] / np.linalg.norm(sc.xyz, axis=1)))
    # 1 cm range noise moves points along their ray only: elevation is exact.
    assert elev.min() >= -0.8 - 1e-3
    assert elev.max() <= 89.4 + 1e-3


@pytest.mark.slow
@pytest.mark.parametrize(("mount", "height_m"), MOUNT_CASES)
def test_world_kept(mount: str, height_m: float) -> None:
    """sec:eval-body: at most 0.2% of world returns labelled sensor-fixed, both mounts."""
    sc = S.cached(mount, height_m)
    for rig_mask in (True, False):
        flag = _mask(mount, height_m, rig_mask).point_flag
        rate = float(np.mean(flag[sc.label == S.WORLD]))
        assert rate <= 0.002, (rig_mask, rate)


@pytest.mark.slow
@pytest.mark.parametrize(("mount", "height_m"), MOUNT_CASES)
def test_dilation_stays_in_ball(mount: str, height_m: float) -> None:
    """sec:body-mask: dilation never adds voxels with |c_v| > r_b (M_0 empty here)."""
    m = _mask(mount, height_m, False)
    if m.voxels.shape[0]:
        c = m.grid.centres(m.voxels.astype(np.int64))
        assert np.linalg.norm(c, axis=1).max() <= load_ingest_config().body_mask.radius_m


@pytest.mark.slow
@pytest.mark.parametrize(("mount", "height_m"), MOUNT_CASES)
def test_operator_masked(mount: str, height_m: float) -> None:
    """sec:eval-body: >= 99% of operator returns in the field of view labelled (ingest only).

    The spec counts the ingest mask and the second pass together; the second pass
    does not exist yet, so this holds the ingest mask to the full criterion.
    """
    sc = S.cached(mount, height_m)
    op = sc.label != S.WORLD
    rate = float(np.mean(_mask(mount, height_m, True).point_flag[op]))
    assert rate >= 0.99, rate


@pytest.mark.slow
@pytest.mark.parametrize(("mount", "height_m"), MOUNT_CASES)
def test_offset_mast_masked_without_rig_mask(mount: str, height_m: float) -> None:
    """sec:eval-body: with M_0 empty, the offset camera mast is masked automatically."""
    sc = S.cached(mount, height_m)
    mast = sc.label == S.OFFSET_MAST
    assert mast.sum() > 1000
    rate = float(np.mean(_mask(mount, height_m, False).point_flag[mast]))
    assert rate >= 0.99, rate


@pytest.mark.slow
@pytest.mark.parametrize(("mount", "height_m"), MOUNT_CASES)
def test_axis_mast_removed_by_rig_mask(mount: str, height_m: float) -> None:
    """sec:eval-body: with the on-axis mast in M_0, none of its returns survive.

    Tilted, the mast above the dome is outside the field of view (no returns).
    """
    sc = S.cached(mount, height_m)
    mast = sc.label == S.AXIS_MAST
    if mount == "dome_up":
        assert mast.sum() > 1000
    else:
        assert mast.sum() == 0
    assert _mask(mount, height_m, True).point_flag[mast].all()


def test_handle_not_visible() -> None:
    """The handle below the sensor is never observed (its axis passes through L's origin)."""
    for mount in S.MOUNTS:
        sc = S.render(mount, 1.2, duration_s=5.0, rate_hz=20_000.0)
        assert not (sc.label == S.HANDLE).any()


def test_safe_motion_surface_and_line() -> None:
    """eq:body-normal-safe and eq:body-line-safe on hand-computed cases."""
    from twinlidar.ingest.body_mask import (
        FIT_LINE,
        FIT_NONE,
        FIT_SURFACE,
        _safe_motion,  # pyright: ignore[reportPrivateUsage]
    )

    z = np.array([0.0, 0.0, 1.0])
    disp = np.array([[[0.3, 0.0, 0.04], [0.0, 0.0, 0.3], [0.3, 0.0, 0.04]]])  # (1, 3, 3)
    kind = np.array([[FIT_SURFACE, FIT_LINE, FIT_NONE]], dtype=np.int8)
    axis = np.broadcast_to(z, (1, 3, 3)).copy()
    sigma = np.full((1, 3), 0.1)
    d = _safe_motion(kind, axis, sigma, disp)
    # Surface (normal z): 0.04 along the normal minus 0.1 * 0.3 of sliding.
    # Line (axis z): sliding 0.3 along the line discounted to -0.03; no motion across.
    # No fit: the full displacement.
    np.testing.assert_allclose(d[0], [0.04 - 0.03, 0.0 - 0.1 * 0.3, np.hypot(0.3, 0.04)])


def test_floor_under_yaw_not_informative() -> None:
    """eq:body-normal-safe: a floor voxel under pure yaw is not informative, a tilt is."""
    from twinlidar.ingest.body_mask import (
        FIT_SURFACE,
        VoxelGrid,
        WindowHits,
        _chunk_mask,  # pyright: ignore[reportPrivateUsage]
    )

    cfg = load_ingest_config().body_mask
    grid = VoxelGrid.make(cfg.voxel_m, cfg.radius_m)
    v = grid.index(np.array([[0.3, 0.2, -0.8]]))
    up = np.array([[0.0, 0.0, 1.0]])
    hit = WindowHits(
        v, np.array([FIT_SURFACE], np.int8), up, np.array([cfg.sigma_n_min_rad]), grid.centres(v)
    )
    k = 30
    yaw = so3_exp(np.c_[np.zeros(k), np.zeros(k), np.linspace(0, 6.0, k)])
    # Hit in every window: sensor-fixed-like if every pair were informative.
    masked, _ = _chunk_mask([hit] * k, [np.zeros(0, np.int64)] * k, yaw, grid, cfg)
    assert masked.shape[0] == 0  # pure yaw: no informative pairs for the floor
    tilt = so3_exp(np.c_[0.5 * np.sin(np.arange(k)), np.zeros(k), np.linspace(0, 6.0, k)])
    masked, _ = _chunk_mask([hit] * k, [np.zeros(0, np.int64)] * k, tilt, grid, cfg)
    assert masked.shape[0] == 1  # same hits with tilt: informative and consistent -> masked


def _tilt_rotations(k: int) -> np.ndarray:
    return so3_exp(np.c_[0.5 * np.sin(np.arange(k)), np.zeros(k), np.linspace(0, 6.0, k)])


def test_pass_through_judged_at_hit_scale() -> None:
    """sec:body-mask: f_{v,k} counts only when h_{v,k} = 0 (same scale as the hit)."""
    from twinlidar.ingest.body_mask import (
        FIT_NONE,
        VoxelGrid,
        WindowHits,
        _chunk_mask,  # pyright: ignore[reportPrivateUsage]
    )

    cfg = load_ingest_config().body_mask
    grid = VoxelGrid.make(cfg.voxel_m, cfg.radius_m)
    v = grid.index(np.array([[0.5, 0.3, 0.2]]))
    k = 30
    hit = WindowHits(
        v, np.array([FIT_NONE], np.int8), np.zeros((1, 3)), np.zeros(1), grid.centres(v)
    )
    # Hit in every window and also crossed by rays (a silhouette voxel): still masked.
    masked, _ = _chunk_mask([hit] * k, [v] * k, _tilt_rotations(k), grid, cfg)
    assert masked.tolist() == v.tolist()
    # Seen empty in windows where it is not hit: F_v > f_max, not masked.
    hits = [
        hit
        if i % 2 == 0
        else WindowHits(*(x[:0] for x in (hit.voxels, hit.kind, hit.axis, hit.sigma, hit.centre)))
        for i in range(k)
    ]
    masked, _ = _chunk_mask(hits, [v] * k, _tilt_rotations(k), grid, cfg)
    assert masked.shape[0] == 0


def test_boundary_guard_vetoes_surface_continuing_outside() -> None:
    """sec:body-mask, boundary guard: a plane cut by the ball edge is vetoed with its patch."""
    from twinlidar.ingest.body_mask import (
        FIT_SURFACE,
        VoxelGrid,
        WindowHits,
        _boundary_guard,  # pyright: ignore[reportPrivateUsage]
    )

    cfg = load_ingest_config().body_mask
    grid = VoxelGrid.make(cfg.voxel_m, cfg.radius_m)
    # A horizontal plane z = -0.9: three candidate voxels in a row, the outer one
    # within 2 s_b of the ball edge; one unrelated candidate near the sensor.
    pts = np.array(
        [[0.375, 0.025, -0.9], [0.325, 0.025, -0.9], [0.275, 0.025, -0.9], [0.2, 0.2, 0.2]]
    )
    vox = grid.index(pts)
    order = np.argsort(vox)
    vox = vox[order]
    n = int(vox.shape[0])
    centre = grid.centres(vox)
    axis = np.tile([0.0, 0.0, 1.0], (n, 1))
    wh = WindowHits(vox, np.full(n, FIT_SURFACE, np.int8), axis, np.full(n, 0.05), centre)
    k = 6
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1.0, 1.0, (4000, 2))
    plane = np.c_[xy, np.full(4000, -0.9) + rng.normal(0, 0.005, 4000)]
    r = np.linalg.norm(plane, axis=1)
    shell_on = plane[(r > cfg.radius_m) & (r <= cfg.radius_m + cfg.guard_shell_m)]
    kept = _boundary_guard(vox, [wh] * k, [shell_on] * k, grid, cfg)
    sensor_side = grid.index(pts[3:4])
    assert kept.tolist() == sensor_side.tolist()  # the whole coplanar row is vetoed
    # Shell returns off the plane (a wall 20 cm lower) give no support: nothing vetoed.
    shell_off = shell_on - np.array([0.0, 0.0, 0.2])
    kept = _boundary_guard(vox, [wh] * k, [shell_off] * k, grid, cfg)
    assert kept.tolist() == vox.tolist()


def test_boundary_guard_spreads_to_voxels_without_fit() -> None:
    """sec:body-mask: a voxel without a fit is removed by the spreading if it lies on the patch."""
    from twinlidar.ingest.body_mask import (
        FIT_NONE,
        FIT_SURFACE,
        VoxelGrid,
        WindowHits,
        _boundary_guard,  # pyright: ignore[reportPrivateUsage]
    )

    cfg = load_ingest_config().body_mask
    grid = VoxelGrid.make(cfg.voxel_m, cfg.radius_m)
    # Edge voxel with a floor fit (z = -0.9); a no-fit neighbour on the floor (its
    # 3-4 returns at z = -0.9); a no-fit neighbour 10 cm above the floor plane.
    pts = np.array([[0.375, 0.025, -0.9], [0.325, 0.025, -0.9], [0.375, 0.075, -0.8]])
    vox = grid.index(pts)
    order = np.argsort(vox)
    vox, pts = vox[order], pts[order]
    n = int(vox.shape[0])
    edge = int(np.flatnonzero(np.isclose(pts[:, 0], 0.375) & np.isclose(pts[:, 2], -0.9))[0])
    kind = np.full(n, FIT_NONE, np.int8)
    kind[edge] = FIT_SURFACE
    centre = pts.copy()  # fit centroids: the returns' mean
    wh = WindowHits(vox, kind, np.tile([0.0, 0.0, 1.0], (n, 1)), np.full(n, 0.05), centre)
    rng = np.random.default_rng(1)
    xy = rng.uniform(-1.0, 1.0, (4000, 2))
    plane = np.c_[xy, np.full(4000, -0.9) + rng.normal(0, 0.005, 4000)]
    r = np.linalg.norm(plane, axis=1)
    shell = plane[(r > cfg.radius_m) & (r <= cfg.radius_m + cfg.guard_shell_m)]
    kept = _boundary_guard(vox, [wh] * 6, [shell] * 6, grid, cfg)
    above = grid.index(np.array([[0.375, 0.075, -0.8]]))
    assert kept.tolist() == above.tolist()


def test_no_rotation_inherits_empty_mask() -> None:
    """A still sensor gives no informative pairs: the chunk inherits (here: nothing)."""
    cfg = load_ingest_config().body_mask
    sc = S.render("dome_up", 1.2, seed=1, rate_hz=30_000.0, rotate=False)
    mask = compute_body_mask(sc.pt_t_ns, sc.xyz, sc.imu_t_ns, sc.gyro, sc.gyro_bias, np.eye(3), cfg)
    assert mask.chunk_inherited.all()
    assert not mask.point_flag.any()
    assert (sc.label != S.WORLD).any()


def test_rig_box_always_masked() -> None:
    """M_0 is masked whatever the motion: the on-axis mast with a still sensor."""
    sc = S.render("dome_up", 1.2, seed=2, rate_hz=30_000.0, rotate=False, axis_mast=True)
    cfg = replace(load_ingest_config().body_mask, rig_boxes=(S.axis_mast_box(sc.r_rl),))
    mask = compute_body_mask(sc.pt_t_ns, sc.xyz, sc.imu_t_ns, sc.gyro, sc.gyro_bias, np.eye(3), cfg)
    mast = sc.label == S.AXIS_MAST
    assert mast.sum() > 100
    assert mask.point_flag[mast].all()


def test_patch_join_counts_differing_fit_kinds_as_failures() -> None:
    """sec:body-mask: coplanarity must hold in half the windows where both voxels have fits.

    One coplanar surface/surface window and five surface/line windows: 1 of 6, no join.
    """
    from twinlidar.ingest.body_mask import (
        FIT_LINE,
        FIT_SURFACE,
        _joins_patch,  # pyright: ignore[reportPrivateUsage]
    )

    k = 6
    hit = np.ones((k, 2), dtype=bool)
    kind = np.full((k, 2), FIT_SURFACE, dtype=np.int8)
    kind[1:, 1] = FIT_LINE
    axis = np.tile([0.0, 0.0, 1.0], (k, 2, 1))
    centre = np.zeros((k, 2, 3))
    centre[:, 1] = [0.05, 0.0, 0.0]  # u's centre on i's plane z = 0
    cos_max = float(np.cos(np.radians(10.0)))
    assert not _joins_patch(0, 1, hit, kind, axis, centre, cos_max, 0.05)
    kind[1:3, 1] = FIT_SURFACE  # now coplanar in 3 of 6 windows: joins
    assert _joins_patch(0, 1, hit, kind, axis, centre, cos_max, 0.05)


@pytest.mark.slow
def test_point_labels_follow_nearest_chunk() -> None:
    """Every point is labelled by the chunk whose centre is nearest in time (sliced labelling).

    Reference: the direct rule, one chunk test per point, on a multi-chunk scene.
    """
    cfg = load_ingest_config().body_mask
    sc = S.render("dome_up", 1.2, seed=3, duration_s=95.0, rate_hz=20_000.0)
    mask = compute_body_mask(sc.pt_t_ns, sc.xyz, sc.imu_t_ns, sc.gyro, sc.gyro_bias, np.eye(3), cfg)
    n_chunks = int(mask.chunk_t0_ns.shape[0])
    assert n_chunks >= 3
    centres = (mask.chunk_t0_ns + mask.chunk_t1_ns) // 2
    chunk = np.argmin(np.abs(sc.pt_t_ns[:, None] - centres[None, :]), axis=1)
    vox = mask.grid.index(sc.xyz)
    expected = np.zeros(sc.pt_t_ns.shape[0], dtype=bool)
    for c in range(n_chunks):
        sel = (chunk == c) & (vox >= 0)
        m = mask.voxels[mask.chunk_offsets[c] : mask.chunk_offsets[c + 1]]
        expected[sel] = np.isin(vox[sel], m)
    assert expected.any()
    np.testing.assert_array_equal(mask.point_flag, expected)


def test_boundary_guard_spreads_across_sparse_hole() -> None:
    """sec:body-mask: a carried fit bridges a sparse hole; an object just off the plane stays.

    A floor row z = -0.9 from the ball edge inwards: two voxels with fits, a hole of
    two voxels without one, two more with fits. Next to the hole, a no-fit object
    whose returns sit 7 cm above the floor (s_b = 5 cm).
    """
    from twinlidar.ingest.body_mask import (
        FIT_NONE,
        FIT_SURFACE,
        VoxelGrid,
        WindowHits,
        _boundary_guard,  # pyright: ignore[reportPrivateUsage]
    )

    cfg = load_ingest_config().body_mask
    grid = VoxelGrid.make(cfg.voxel_m, cfg.radius_m)
    floor_x = [0.375, 0.325, 0.275, 0.225, 0.175, 0.125]
    hole_x = {0.275, 0.225}
    pts = np.array([[x, 0.025, -0.9] for x in floor_x] + [[0.225, 0.075, -0.83]])
    vox = grid.index(pts)
    assert np.unique(vox).shape[0] == pts.shape[0]
    g = grid.size
    ijk = np.stack(np.unravel_index(vox, (g, g, g)), axis=1)
    hole_ijk = ijk[floor_x.index(0.225)]
    assert np.max(np.abs(ijk[-1] - hole_ijk)) == 1  # the object touches the hole
    order = np.argsort(vox)
    vox, pts = vox[order], pts[order]
    n = int(vox.shape[0])
    on_floor = np.isclose(pts[:, 2], -0.9)
    in_hole = on_floor & np.isin(np.round(pts[:, 0], 3), sorted(hole_x))
    kind = np.where(on_floor & ~in_hole, FIT_SURFACE, FIT_NONE).astype(np.int8)
    centre = pts.copy()  # fit centres and no-fit centroids: the returns' mean
    wh = WindowHits(vox, kind, np.tile([0.0, 0.0, 1.0], (n, 1)), np.full(n, 0.05), centre)
    rng = np.random.default_rng(2)
    xy = rng.uniform(-1.0, 1.0, (4000, 2))
    plane = np.c_[xy, np.full(4000, -0.9) + rng.normal(0, 0.005, 4000)]
    r = np.linalg.norm(plane, axis=1)
    shell = plane[(r > cfg.radius_m) & (r <= cfg.radius_m + cfg.guard_shell_m)]
    kept = _boundary_guard(vox, [wh] * 6, [shell] * 6, grid, cfg)
    obj = grid.index(np.array([[0.225, 0.075, -0.83]]))
    assert kept.tolist() == obj.tolist()  # the whole floor row is vetoed, the object kept


def test_window_rotation_uses_nearest_imu_sample() -> None:
    """A 0.500 s midpoint between samples at 0.496 s and 0.520 s uses 0.496 s."""
    from twinlidar.ingest.body_mask import nearest_sample

    t = np.array([0, 496_000_000, 520_000_000, 600_000_000], dtype=np.int64)
    q = np.array([-5, 500_000_000, 510_000_000, 508_000_000, 700_000_000], dtype=np.int64)
    assert nearest_sample(t, q).tolist() == [0, 1, 2, 1, 3]


def test_no_rotation_evidence_across_imu_outage() -> None:
    """A still sensor with a 6 s IMU outage after a 0.5 rad/s reading: nothing is masked.

    Integrating the last rate across the outage invents a 3 rad turn; cross-outage
    pairs would then call the static world sensor-fixed.
    """
    cfg = load_ingest_config().body_mask
    # Tilted mount carried at 0.6 m: the floor lies inside the 1 m search ball.
    sc = S.render("tilted", 0.6, seed=4, rate_hz=20_000.0, rotate=False, sway=False)
    t = sc.imu_t_ns
    t_mid = int(t[0]) + 12 * 10**9
    keep = (t < t_mid) | (t >= t_mid + 6 * 10**9)
    imu_t = t[keep]
    gyro = sc.gyro[keep].copy()
    gyro[np.searchsorted(imu_t, t_mid) - 1] = sc.gyro_bias + np.array([0.0, 0.0, 0.5])
    mask = compute_body_mask(sc.pt_t_ns, sc.xyz, imu_t, gyro, sc.gyro_bias, np.eye(3), cfg)
    world = sc.label == S.WORLD
    assert np.count_nonzero(world & (np.linalg.norm(sc.xyz, axis=1) <= cfg.radius_m)) > 1000
    assert not mask.point_flag[world].any()


def test_rig_box_outside_search_ball_is_masked() -> None:
    """M_0 is independent of the search ball: a camera box at 1.2 m (r_b = 1 m) is masked."""
    cfg = replace(load_ingest_config().body_mask, rig_boxes=((-0.1, -0.1, 1.1, 0.1, 0.1, 1.3),))
    xyz = np.array([[0.0, 0.0, 1.2], [0.05, -0.05, 1.15], [0.0, 0.0, 1.5], [0.3, 0.0, 0.0]])
    t0 = 1_797_000_000_000_000_000
    pt_t = t0 + np.arange(4, dtype=np.int64) * 1_000_000
    imu_t = t0 + np.arange(10, dtype=np.int64) * 4_000_000
    gyro = np.zeros((10, 3))
    mask = compute_body_mask(pt_t, xyz.astype(np.float32), imu_t, gyro, np.zeros(3), np.eye(3), cfg)
    assert mask.point_flag.tolist() == [True, True, False, False]
