"""Synthetic operator scene for the ingest body-mask tests (spec sec:synthetic, sec:eval-body).

A box room is scanned by an L2 carried on a handheld rig. Rays are drawn only
inside the L2's field of view (``fov_directions``). The lidar frame L is placed on
the rig by a mounting rotation R_RL (dome up, or tilted 45 deg forward-down), and
the operator meshes are attached to the rig, so what the sensor sees follows from
the mount.

Rig frame R: origin at the lidar, x forward, y left, z up. The operator stands
behind the sensor, held at chest height. Body meshes (torso, head, raised arm)
sway relative to the rig below 1 Hz (5 cm, 5 deg); hardware (handle, masts) is
rigid. This is a simplified stand-in for the full Chapter 12 scene: a room only,
no corridor stretch, no moving objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from jaxtyping import Float32, Float64, Int8, Int64

from twinlidar.conventions import so3_exp, so3_log

from .synth import fov_directions

ROOM_LO = np.array([-3.0, -2.5, 0.0])
ROOM_HI = np.array([3.0, 2.5, 3.0])

# Mounting rotations R_RL (L -> rig). Tilted: +z_L forward and 45 deg down.
MOUNTS: dict[str, Float64[np.ndarray, "3 3"]] = {
    "dome_up": np.eye(3),
    "tilted": so3_exp(np.array([0.0, np.radians(135.0), 0.0])),
}

# Labels of returns.
WORLD, BODY, HANDLE, OFFSET_MAST, AXIS_MAST = 0, 1, 2, 3, 4

# Operator, rig frame (m). Body pivot (waist) for the sway.
PIVOT = np.array([-0.4, 0.0, -0.25])
TORSO = (np.array([-0.4, 0.0, -0.5]), np.array([-0.4, 0.0, 0.1]), 0.2)  # shoulders above xy
HEAD_C, HEAD_R = np.array([-0.4, 0.0, 0.25]), 0.11
ARM = (np.array([-0.35, -0.2, 0.05]), np.array([-0.05, -0.3, 0.35]), 0.045)  # raised arm
HANDLE_SEG = (np.array([0.0, 0.0, -0.05]), np.array([0.0, 0.0, -0.45]), 0.02)  # to the hand
# Second sensor: mast with a camera box 0.3 m above the lidar, 0.6 m sideways.
OFFSET_MAST_SEG = (np.array([0.0, 0.6, -0.05]), np.array([0.0, 0.6, 0.3]), 0.015)
OFFSET_CAM = (np.array([-0.05, 0.57, 0.3]), np.array([0.05, 0.63, 0.36]))
# Variant: the same mast directly above the dome (on the yaw axis).
AXIS_MAST_SEG = (np.array([0.0, 0.0, 0.05]), np.array([0.0, 0.0, 0.3]), 0.015)
AXIS_CAM = (np.array([-0.05, -0.03, 0.3]), np.array([0.05, 0.03, 0.36]))


def _ray_cylinder(
    o: np.ndarray, d: np.ndarray, a: np.ndarray, b: np.ndarray, r: float
) -> np.ndarray:
    """Distance along unit rays (o, d) to the side of the finite cylinder a-b (inf if missed)."""
    u = (b - a) / np.linalg.norm(b - a)
    w = o - a
    dp = d - (d @ u)[:, None] * u
    wp = w - (w @ u)[:, None] * u
    qa = np.sum(dp * dp, axis=1)
    qb = 2.0 * np.sum(dp * wp, axis=1)
    qc = np.sum(wp * wp, axis=1) - r * r
    disc = qb * qb - 4.0 * qa * qc
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-qb - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * qa)
    s = np.sum((w + t[:, None] * d) * u, axis=1)
    ok = (disc >= 0) & (qa > 1e-12) & (t > 0) & (s >= 0) & (s <= np.linalg.norm(b - a))
    return np.where(ok, t, np.inf)


def _ray_sphere(o: np.ndarray, d: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    w = o - c
    b = np.sum(d * w, axis=1)
    disc = b * b - (np.sum(w * w, axis=1) - r * r)
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    return np.where((disc >= 0) & (t > 0), t, np.inf)


def _ray_box(
    o: np.ndarray, d: np.ndarray, lo: np.ndarray, hi: np.ndarray, inside: bool
) -> np.ndarray:
    """Distance along unit rays to an axis-aligned box (exit distance if ``inside``)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    if inside:
        return tmax
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0)
    return np.where(hit, tmin, np.inf)


def rig_rotation(t: Float64[np.ndarray, " N"], rotate: bool) -> Float64[np.ndarray, "N 3 3"]:
    """R_WR(t): yaw sweep with pitch/roll wobble of about +-0.3 rad (handheld), or fixed."""
    if not rotate:
        return np.broadcast_to(so3_exp(np.array([0.05, -0.03, 0.4])), (t.shape[0], 3, 3)).copy()
    z = np.zeros_like(t)
    yaw = so3_exp(np.c_[z, z, 0.8 * t])
    pitch = so3_exp(np.c_[z, 0.3 * np.sin(0.5 * t + 1.0), z])
    roll = so3_exp(np.c_[0.35 * np.sin(0.7 * t), z, z])
    return yaw @ pitch @ roll


def _sway(t: Float64[np.ndarray, " N"]) -> tuple[np.ndarray, np.ndarray]:
    """Body pose relative to the rig: rotation about PIVOT (<= 5 deg) and offset (<= 5 cm)."""
    rv = (
        np.radians(5.0)
        * np.c_[
            np.sin(2 * np.pi * 0.23 * t),
            np.sin(2 * np.pi * 0.37 * t + 1.0),
            np.sin(2 * np.pi * 0.17 * t + 2.0),
        ]
        / np.sqrt(3.0)
    )
    off = (
        0.05
        * np.c_[
            np.sin(2 * np.pi * 0.31 * t + 0.5),
            np.sin(2 * np.pi * 0.19 * t),
            np.sin(2 * np.pi * 0.41 * t + 1.5),
        ]
        / np.sqrt(3.0)
    )
    return so3_exp(rv), off


@dataclass(frozen=True)
class Scene:
    """A rendered scene: returns in L with labels, and the IMU (B = L axes)."""

    mount: str
    height_m: float
    pt_t_ns: Int64[np.ndarray, " N"]
    xyz: Float32[np.ndarray, "N 3"]
    label: Int8[np.ndarray, " N"]
    imu_t_ns: Int64[np.ndarray, " M"]
    gyro: Float64[np.ndarray, "M 3"]
    gyro_bias: Float64[np.ndarray, "3"]
    r_rl: Float64[np.ndarray, "3 3"]


def render(
    mount: str,
    height_m: float,
    *,
    seed: int = 0,
    duration_s: float = 30.0,
    rate_hz: float = 64_000.0,
    rotate: bool = True,
    axis_mast: bool = False,
    sway: bool = True,
) -> Scene:
    """Render the operator scene for one mount and carrying height (sensor height, m)."""
    rng = np.random.default_rng(seed)
    r_rl = MOUNTS[mount]
    n = int(duration_s * rate_hz)
    t_s = np.sort(rng.uniform(0, duration_s, n))
    d_l = fov_directions(rng, n)
    d_r = d_l @ r_rl.T
    r_wr = rig_rotation(t_s, rotate)
    o_w = np.c_[0.3 + 0.2 * np.cos(0.3 * t_s), -0.2 + 0.2 * np.sin(0.3 * t_s), height_m + 0 * t_s]
    d_w = np.einsum("nij,nj->ni", r_wr, d_r)
    dist = np.stack([_ray_box(o_w, d_w, ROOM_LO, ROOM_HI, inside=True)])
    labels = [WORLD]

    # Body: transform rays into the swaying body frame (rotation about PIVOT, offset).
    r_s, off = _sway(t_s if sway else 0.0 * t_s)
    o_r = np.zeros((n, 3))
    o_b = np.einsum("nji,nj->ni", r_s, o_r - PIVOT - off) + PIVOT
    d_b = np.einsum("nji,nj->ni", r_s, d_r)
    body = np.minimum.reduce(
        [
            _ray_cylinder(o_b, d_b, *TORSO),
            _ray_sphere(o_b, d_b, HEAD_C, HEAD_R),
            _ray_cylinder(o_b, d_b, *ARM),
        ]
    )
    rig = [
        (HANDLE, _ray_cylinder(o_r, d_r, *HANDLE_SEG)),
        (
            OFFSET_MAST,
            np.minimum(
                _ray_cylinder(o_r, d_r, *OFFSET_MAST_SEG),
                _ray_box(o_r, d_r, *OFFSET_CAM, inside=False),
            ),
        ),
    ]
    if axis_mast:
        rig.append(
            (
                AXIS_MAST,
                np.minimum(
                    _ray_cylinder(o_r, d_r, *AXIS_MAST_SEG),
                    _ray_box(o_r, d_r, *AXIS_CAM, inside=False),
                ),
            )
        )
    dist = np.vstack([dist, body[None], *[x[None] for _, x in rig]])
    labels += [BODY] + [lab for lab, _ in rig]
    first = np.argmin(dist, axis=0)
    label = np.asarray(labels, dtype=np.int8)[first]
    rng_m = dist[first, np.arange(n)] + rng.normal(0, 0.01, n)
    keep = rng_m >= 0.3  # ingest min range
    xyz = (d_l * rng_m[:, None]).astype(np.float32)

    # IMU at 250 Hz: angular velocity of L (= B) in L, plus bias and noise.
    t_imu = np.arange(0.0, duration_s, 0.004)
    ra = rig_rotation(t_imu, rotate) @ r_rl
    rb = rig_rotation(t_imu + 0.004, rotate) @ r_rl
    omega = so3_log(np.swapaxes(ra, 1, 2) @ rb) / 0.004
    bias = np.array([0.003, -0.002, 0.001])
    gyro = omega + bias + rng.normal(0, 0.002, omega.shape)
    return Scene(
        mount=mount,
        height_m=height_m,
        pt_t_ns=np.rint(t_s[keep] * 1e9).astype(np.int64),
        xyz=xyz[keep],
        label=label[keep],
        imu_t_ns=np.rint(t_imu * 1e9).astype(np.int64),
        gyro=gyro,
        gyro_bias=bias,
        r_rl=r_rl,
    )


@lru_cache(maxsize=4)
def cached(mount: str, height_m: float) -> Scene:
    """Standard scene with both masts, shared by the slow sec:eval-body tests."""
    return render(mount, height_m, axis_mast=True)


def box_in_l(
    r_rl: Float64[np.ndarray, "3 3"], points_r: np.ndarray, margin: float
) -> tuple[float, float, float, float, float, float]:
    """Axis-aligned box in L enclosing rig-frame points plus a margin (a rig_boxes entry)."""
    p = np.asarray(points_r, dtype=np.float64) @ r_rl  # R_LR p = R_RL^T p
    lo, hi = p.min(axis=0) - margin, p.max(axis=0) + margin
    return (lo[0], lo[1], lo[2], hi[0], hi[1], hi[2])


def handle_box(r_rl: Float64[np.ndarray, "3 3"]) -> tuple[float, float, float, float, float, float]:
    a, b, r = HANDLE_SEG
    return box_in_l(r_rl, np.vstack([a, b]), r + 0.03)


def axis_mast_box(
    r_rl: Float64[np.ndarray, "3 3"],
) -> tuple[float, float, float, float, float, float]:
    a, b, r = AXIS_MAST_SEG
    lo, hi = AXIS_CAM
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    return box_in_l(r_rl, np.vstack([a, b, corners]), r + 0.03)
