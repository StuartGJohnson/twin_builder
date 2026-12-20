"""Ray casting of the L2 returns (sec:synthetic, Sensor synthesis and Fault injection).

Each ray is cast at its stamped time plus the clock offset (eq:clock-offset), from
the truth pose of L (eq:point-world-spline), against

* the static scene (world frame), with glass passing 90% of rays through;
* the moving box (its own frame, translating);
* the rig hardware (rig frame) and the swaying operator body (body frame).

The nearest hit wins. Range noise sigma_r and pointing noise sigma_perp
(eq:point-cov) are added; returns beyond the reflectivity-dependent maximum range
drop out; at depth edges, where sub-rays across the beam footprint disagree by more
than ``mixed_jump_m``, the range is the mean over the footprint (a mixed return).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int8, Int64, UInt8

from twinlidar.synthetic.config import ReturnsConfig, ScanConfig
from twinlidar.synthetic.meshes import Caster, Part
from twinlidar.synthetic.scan import l2_rays, range_from_raw, raw_range_mm, scan_angles
from twinlidar.trajectory import Spline, evaluate

# Maps (t_s, o_W, d_W, o_R, d_R) to rays in a layer's own frame.
RayMap = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]


@dataclass(frozen=True)
class Layer:
    """Parts sharing one frame, with the map from world/rig rays into that frame."""

    caster: Caster
    labels: Int64[np.ndarray, " K"]  # return label of each part
    reflectivity: Float64[np.ndarray, " K"]
    return_probability: Float64[np.ndarray, " K"]
    to_frame: RayMap


def make_layer(parts: list[Part], labels: list[int], to_frame: RayMap) -> Layer:
    return Layer(
        Caster(parts),
        np.asarray(labels, dtype=np.int64),
        np.array([p.reflectivity for p in parts], dtype=np.float64),
        np.array([p.return_probability for p in parts], dtype=np.float64),
        to_frame,
    )


@dataclass(frozen=True)
class Ghost:
    """Returns in [start_s, start_s + duration_s) are cast from T_WL * dT (sec:synthetic)."""

    start_s: float
    duration_s: float
    d_rot: Float64[np.ndarray, "3 3"]
    d_pos: Float64[np.ndarray, "3"]


@dataclass(frozen=True)
class Rendered:
    """Returns of one chunk that came back, in emission order.

    Attributes:
        index: index of the ray in the recording, shape (N,).
        xyz: published point in L (m), shape (N, 3).
        intensity: 0..255 (integer-valued float32 as the driver publishes), shape (N,).
        label: return label (operator.LABEL_NAMES), shape (N,).
        ghost: cast from the ghost pose, shape (N,).
        x_world: noise-free hit point in W (m), shape (N, 3).
        mixed: a mixed return at a depth edge, shape (N,).
    """

    index: Int64[np.ndarray, " N"]
    xyz: Float32[np.ndarray, "N 3"]
    intensity: Float32[np.ndarray, " N"]
    label: Int8[np.ndarray, " N"]
    ghost: Bool[np.ndarray, " N"]
    x_world: Float32[np.ndarray, "N 3"]
    mixed: Bool[np.ndarray, " N"]


def max_range(ret: ReturnsConfig, reflectivity: Float64[np.ndarray, " N"]) -> np.ndarray:
    """Maximum range (m): linear in reflectivity through (0.1, low) and (0.9, high), >= 0."""
    slope = (ret.max_range_high_m - ret.max_range_low_m) / 0.8
    return np.clip(ret.max_range_low_m + slope * (reflectivity - 0.1), 0.0, ret.max_range_high_m)


def nearest_hit(
    layers: list[Layer],
    t_s: np.ndarray,
    o_w: np.ndarray,
    d_w: np.ndarray,
    o_r: np.ndarray,
    d_r: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest hit over all layers: distance (m), label, reflectivity, |cos incidence|.

    Rays that hit a part with return probability p < 1 return with probability p;
    otherwise they continue from just beyond the surface (up to three surfaces).
    """
    n = t_s.shape[0]
    best = np.full(n, np.inf)
    label = np.full(n, -1, dtype=np.int64)
    refl = np.zeros(n)
    cos = np.zeros(n)
    for layer in layers:
        o, d = layer.to_frame(t_s, o_w, d_w, o_r, d_r)
        travelled = np.zeros(n)
        todo = np.arange(n, dtype=np.int64)
        for _ in range(3):
            if todo.shape[0] == 0:
                break
            h = layer.caster.cast(o[todo] + travelled[todo, None] * d[todo], d[todo])
            hit = h.part >= 0
            prob = np.ones(todo.shape[0])
            refl_h = np.zeros(todo.shape[0])
            prob[hit] = layer.return_probability[h.part[hit]]
            refl_h[hit] = layer.reflectivity[h.part[hit]]
            passes = np.asarray(hit & (rng.random(todo.shape[0]) >= prob), dtype=bool)
            ret = np.asarray(hit & ~passes, dtype=bool)
            dist = travelled[todo] + h.t
            idx = np.asarray(todo[ret], dtype=np.int64)
            closer = dist[ret] < best[idx]
            sel = np.asarray(idx[closer], dtype=np.int64)
            best[sel] = dist[ret][closer]
            label[sel] = layer.labels[h.part[ret][closer]]
            refl[sel] = refl_h[ret][closer]
            cos[sel] = h.cos_incidence[ret][closer]
            travelled[todo[passes]] = dist[passes] + 1e-4
            todo = np.asarray(todo[passes], dtype=np.int64)
    return best, label, refl, cos


def _perpendiculars(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to each row of u (unit rows)."""
    ref = np.where(np.abs(u[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(u, e1)


def render_chunk(
    *,
    index: Int64[np.ndarray, " N"],
    t_stamp_ns: Int64[np.ndarray, " N"],
    t_rel_s: Float64[np.ndarray, " N"],
    j: Int64[np.ndarray, " N"],
    delta_ns: int,
    t0_ns: int,
    spline: Spline,
    t_bl: Float64[np.ndarray, "4 4"],
    r_rl: Float64[np.ndarray, "3 3"],
    layers: list[Layer],
    ghost: Ghost | None,
    scan: ScanConfig,
    ret: ReturnsConfig,
    rng: np.random.Generator,
) -> Rendered:
    """Cast one chunk of rays.

    Args:
        index: ray indices in the recording, shape (N,).
        t_stamp_ns: stamped lidar times (ns, host clock), shape (N,).
        t_rel_s: stamped times (s after t0), used for the scan angles, shape (N,).
        j: index within the packet, shape (N,).
        delta_ns: clock offset delta_LB (ns): the ray is cast at t_stamp + delta.
        t0_ns: first sample time (ns); scene motion (moving box, sway) uses s after it.
        spline: truth T_WB.
        t_bl: extrinsic T_BL.
        r_rl: mounting rotation R_RL.
        layers: what to cast against.
        ghost: the ghost fault, if any.
        scan: scan pattern.
        ret: return model.
        rng: random generator (noise, glass, mixed-return sub-rays).
    """
    n = index.shape[0]
    t_true_ns = t_stamp_ns + delta_ns
    t_s = (t_true_ns - t0_ns) * 1e-9
    st = evaluate(spline, t_true_ns)
    r_wl = st.r @ t_bl[:3, :3]
    p_wl = np.einsum("nij,j->ni", st.r, t_bl[:3, 3]) + st.p
    is_ghost = np.zeros(n, dtype=bool)
    if ghost is not None:
        is_ghost = (t_s >= ghost.start_s) & (t_s < ghost.start_s + ghost.duration_s)
        if np.any(is_ghost):
            p_wl[is_ghost] = p_wl[is_ghost] + r_wl[is_ghost] @ ghost.d_pos
            r_wl[is_ghost] = r_wl[is_ghost] @ ghost.d_rot

    theta, alpha = scan_angles(scan, t_rel_s, j)
    o_l, u_l = l2_rays(scan, theta, alpha)

    def cast(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        o_w = np.einsum("nij,nj->ni", r_wl, o_l) + p_wl
        d_w = np.einsum("nij,nj->ni", r_wl, u)
        o_r = o_l @ r_rl.T
        d_r = u @ r_rl.T
        return nearest_hit(layers, t_s, o_w, d_w, o_r, d_r, rng)

    dist, label, refl, cos = cast(u_l)
    hit = np.isfinite(dist)

    # Mixed returns at depth edges: four sub-rays across the beam footprint.
    e1, e2 = _perpendiculars(u_l)
    f = ret.footprint_rad
    sub: list[np.ndarray] = []
    for a, b in ((f, 0.0), (-f, 0.0), (0.0, f), (0.0, -f)):
        us = u_l + a * e1 + b * e2
        us /= np.linalg.norm(us, axis=1, keepdims=True)
        sub.append(cast(us)[0])
    all_d = np.stack([dist, *sub], axis=1)
    fin = np.isfinite(all_d)
    lo = np.where(fin, all_d, np.inf).min(axis=1)
    hi = np.where(fin, all_d, -np.inf).max(axis=1)
    mixed = hit & (hi - lo > ret.mixed_jump_m)
    mean = np.where(fin, all_d, 0.0).sum(axis=1) / np.maximum(fin.sum(axis=1), 1)
    r_true = np.where(mixed, mean, dist)

    keep = hit & (dist <= max_range(ret, refl))
    # eq:point-cov: range noise along the ray, pointing noise across it.
    r_noisy = np.asarray(r_true + rng.normal(0.0, ret.sigma_r_m, n), dtype=np.float64)
    r_pub = range_from_raw(scan, raw_range_mm(scan, r_noisy))
    keep &= r_pub > 0.0
    k1, k2 = rng.normal(0.0, ret.sigma_perp_rad, (2, n))
    u_noisy = u_l + k1[:, None] * e1 + k2[:, None] * e2
    u_noisy /= np.linalg.norm(u_noisy, axis=1, keepdims=True)
    xyz = o_l + r_pub[:, None] * u_noisy

    inten = 255.0 * refl * cos * (ret.intensity_ref_m / np.maximum(r_pub, 1e-3)) ** 2
    intensity: UInt8[np.ndarray, " N"] = np.clip(np.rint(inten), 0, 255).astype(np.uint8)
    o_w = np.einsum("nij,nj->ni", r_wl, o_l) + p_wl
    x_world = o_w + np.where(hit, dist, 0.0)[:, None] * np.einsum("nij,nj->ni", r_wl, u_l)
    return Rendered(
        index=index[keep],
        xyz=xyz[keep].astype(np.float32),
        intensity=intensity[keep].astype(np.float32),
        label=label[keep].astype(np.int8),
        ghost=is_ghost[keep],
        x_world=x_world[keep].astype(np.float32),
        mixed=mixed[keep],
    )


def ghost_offset(
    rng: np.random.Generator,
    offset_m: tuple[float, float],
    rotation_deg: tuple[float, float],
) -> tuple[Float64[np.ndarray, "3 3"], Float64[np.ndarray, "3"]]:
    """A random pose offset: translation 0.1-0.5 m and rotation 2-10 deg (sec:synthetic)."""
    from twinlidar.conventions import so3_exp

    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = math.radians(rng.uniform(*rotation_deg))
    dirn = rng.normal(size=3)
    dirn /= np.linalg.norm(dirn)
    return so3_exp(axis * ang), dirn * rng.uniform(*offset_m)
