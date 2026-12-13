"""Ingest body-mask tests, spec sec:body-mask.

The spec's defining test (sec:eval-body) runs the full pipeline on the Chapter 12
operator scene and needs later stages. Until then, this test checks the ingest
mask alone on a simpler scene with the same pass criteria for labels: >= 99% of
operator returns and <= 0.2% of world returns labelled sensor-fixed.
"""

from __future__ import annotations

import numpy as np
import pytest
from jaxtyping import Float64

from twinlidar.conventions import so3_exp, so3_log
from twinlidar.ingest.body_mask import compute_body_mask, gyro_rotations
from twinlidar.ingest.config import load_ingest_config

ROOM_LO = np.array([-3.0, -2.5, 0.0])
ROOM_HI = np.array([3.0, 2.5, 3.0])
SPHERE_C = np.array([-0.5, 0.0, -0.3])  # operator torso proxy, frame L (m)
SPHERE_R = 0.15
BOX_LO = np.array([0.30, 0.30, -0.05])  # second sensor on the mount, frame L
BOX_HI = np.array([0.40, 0.40, 0.05])


def _rotation(t: Float64[np.ndarray, " N"], rotate: bool) -> Float64[np.ndarray, "N 3 3"]:
    """R_WL(t): yaw sweep with roll/pitch wobble (handheld-like), or fixed."""
    if not rotate:
        return np.broadcast_to(so3_exp(np.array([0.05, -0.03, 0.4])), (t.shape[0], 3, 3)).copy()
    yaw = so3_exp(np.c_[np.zeros_like(t), np.zeros_like(t), 0.8 * t])
    pitch = so3_exp(np.c_[np.zeros_like(t), 0.3 * np.sin(0.5 * t + 1.0), np.zeros_like(t)])
    roll = so3_exp(np.c_[0.35 * np.sin(0.7 * t), np.zeros_like(t), np.zeros_like(t)])
    return yaw @ pitch @ roll


def _position(t: Float64[np.ndarray, " N"]) -> Float64[np.ndarray, "N 3"]:
    return np.c_[0.3 + 0.2 * np.cos(0.3 * t), -0.2 + 0.2 * np.sin(0.3 * t), 1.4 + 0 * t]


def _ray_box(
    o: np.ndarray, d: np.ndarray, lo: np.ndarray, hi: np.ndarray, inside: bool
) -> np.ndarray:
    """Distance along unit rays d from origins o to an axis-aligned box (inf if missed)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    if inside:
        return tmax  # exit distance from inside the room
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0)
    return np.where(hit, tmin, np.inf)


def _ray_sphere(d: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    b = d @ c
    disc = b * b - (c @ c - r * r)
    t = b - np.sqrt(np.maximum(disc, 0.0))
    return np.where((disc >= 0) & (t > 0), t, np.inf)


def _scene(seed: int, duration_s: float, rotate: bool, rate_hz: float = 30_000.0):
    rng = np.random.default_rng(seed)
    n = int(duration_s * rate_hz)
    t_s = np.sort(rng.uniform(0, duration_s, n))
    d_l = rng.normal(size=(n, 3))
    d_l /= np.linalg.norm(d_l, axis=1, keepdims=True)
    r_wl = _rotation(t_s, rotate)
    o_w = _position(t_s)
    d_w = np.einsum("nij,nj->ni", r_wl, d_l)
    world = _ray_box(o_w, d_w, ROOM_LO, ROOM_HI, inside=True)
    op = np.minimum(
        _ray_sphere(d_l, SPHERE_C, SPHERE_R),
        _ray_box(np.zeros((n, 3)), d_l, BOX_LO, BOX_HI, inside=False),
    )
    is_op = op < world
    rng_m = np.where(is_op, op, world) + rng.normal(0, 0.01, n)
    xyz = (d_l * rng_m[:, None]).astype(np.float32)
    keep = rng_m >= 0.3  # ingest min range
    pt_t = np.rint(t_s * 1e9).astype(np.int64)

    # IMU at 250 Hz: angular velocity of B (= L, axes parallel) plus bias and noise.
    t_imu = np.arange(0.0, duration_s, 0.004)
    r_a = _rotation(t_imu, rotate)
    r_b = _rotation(t_imu + 0.004, rotate)
    omega = so3_log(np.swapaxes(r_a, 1, 2) @ r_b) / 0.004
    bias = np.array([0.003, -0.002, 0.001])
    gyro = omega + bias + rng.normal(0, 0.002, omega.shape)
    imu_t = np.rint(t_imu * 1e9).astype(np.int64)
    return pt_t[keep], xyz[keep], is_op[keep], imu_t, gyro, bias


def test_gyro_rotation_integration() -> None:
    t = np.arange(0.0, 5.0, 0.004)
    r = _rotation(t, True)
    omega = so3_log(np.swapaxes(r[:-1], 1, 2) @ r[1:]) / 0.004
    rot = gyro_rotations(np.rint(t * 1e9).astype(np.int64), np.r_[omega, omega[-1:]], np.zeros(3))
    err = so3_log(np.swapaxes(rot, 1, 2) @ (r[0].T @ r))
    assert np.max(np.linalg.norm(err, axis=1)) < 1e-9


@pytest.mark.slow
@pytest.mark.parametrize("duration_s", [30.0, 45.0])
def test_operator_masked(duration_s: float) -> None:
    """>= 99% of operator returns labelled sensor-fixed (sec:eval-body criterion)."""
    cfg = load_ingest_config().body_mask
    pt_t, xyz, is_op, imu_t, gyro, bias = _scene(0, duration_s, rotate=True)
    mask = compute_body_mask(pt_t, xyz, imu_t, gyro, bias, np.eye(3), cfg)
    op_rate = float(np.mean(mask.point_flag[is_op]))
    assert op_rate >= 0.99, op_rate
    assert not mask.chunk_inherited.any()


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Spec issue (reported 2026-12-13): with yaw-dominated rotation, the floor and "
        "ceiling inside r_b map onto themselves in L, so the rotation-only test of "
        "sec:body-mask labels them sensor-fixed (~1.4% of world returns here, all at "
        "1.4-1.8 m). Awaiting a spec decision; strict so a fix is noticed."
    ),
)
@pytest.mark.parametrize("duration_s", [30.0, 45.0])
def test_world_kept(duration_s: float) -> None:
    """<= 0.2% of world returns labelled sensor-fixed (sec:eval-body criterion)."""
    cfg = load_ingest_config().body_mask
    pt_t, xyz, is_op, imu_t, gyro, bias = _scene(0, duration_s, rotate=True)
    mask = compute_body_mask(pt_t, xyz, imu_t, gyro, bias, np.eye(3), cfg)
    world_rate = float(np.mean(mask.point_flag[~is_op]))
    assert world_rate <= 0.002, world_rate


def test_no_rotation_inherits_empty_mask() -> None:
    """A still sensor gives no informative pairs: the chunk inherits (here: nothing)."""
    cfg = load_ingest_config().body_mask
    pt_t, xyz, is_op, imu_t, gyro, bias = _scene(1, 30.0, rotate=False)
    mask = compute_body_mask(pt_t, xyz, imu_t, gyro, bias, np.eye(3), cfg)
    assert mask.chunk_inherited.all()
    assert not mask.point_flag.any()
    assert is_op.any()


def test_rig_box_always_masked() -> None:
    from dataclasses import replace

    cfg = replace(load_ingest_config().body_mask, rig_boxes=((-0.7, -0.2, -0.5, -0.3, 0.2, -0.1),))
    pt_t, xyz, is_op, imu_t, gyro, bias = _scene(2, 30.0, rotate=False)
    mask = compute_body_mask(pt_t, xyz, imu_t, gyro, bias, np.eye(3), cfg)
    sphere_pts = np.linalg.norm(xyz - SPHERE_C, axis=1) < SPHERE_R + 0.03
    assert np.mean(mask.point_flag[sphere_pts & is_op]) > 0.95
