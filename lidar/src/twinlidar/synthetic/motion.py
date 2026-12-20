"""Ground-truth motion: the rig's walk and the truth spline of T_WB (sec:synthetic, Trajectories).

Rig frame R: origin at the lidar, x forward, y left, z up. The lidar L sits on the
rig with the mounting rotation R_RL (sec:synthetic, Field of view and mounting);
B is placed by the extrinsic T_BL (eq:extrinsic). The rig walks a closed loop of
the scene after a static start, with

* band-limited random wobble below ``random_max_hz`` (position and rotation),
* a walking bob (1.8 Hz, 2 cm vertical),
* occasional fast turns: a look aside and back at a peak rate of 180 deg/s.

The truth is the cubic B-spline (Chapter 4) whose knots are the rig motion sampled
at the knot times, so its angular velocity and acceleration are exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64

from twinlidar.conventions import se3_from_rt, se3_inverse, so3_exp
from twinlidar.synthetic.config import MotionConfig, RigConfig, SyntheticConfig
from twinlidar.synthetic.scenes import Scene, path_at
from twinlidar.trajectory import Spline, knots_from_poses

# Mounting rotations R_RL (L -> rig). Tilted: +z_L forward and 45 deg down.
MOUNTS: dict[str, tuple[float, float, float]] = {
    "dome_up": (0.0, 0.0, 0.0),
    "tilted": (0.0, math.radians(135.0), 0.0),
}


def mount_rotation(mount: str) -> Float64[np.ndarray, "3 3"]:
    """R_RL of a standard mount."""
    if mount not in MOUNTS:
        raise ValueError(f"unknown mount {mount!r}; expected one of {sorted(MOUNTS)}")
    return so3_exp(np.array(MOUNTS[mount]))


@dataclass(frozen=True)
class Wobble:
    """Sum of sinusoids: amplitude (K,), frequency Hz (K,), phase (K,), per output column."""

    amp: Float64[np.ndarray, "C K"]
    freq: Float64[np.ndarray, "C K"]
    phase: Float64[np.ndarray, "C K"]

    def __call__(self, t: Float64[np.ndarray, " N"]) -> Float64[np.ndarray, "N C"]:
        arg = 2.0 * np.pi * t[:, None, None] * self.freq[None] + self.phase[None]
        return np.sum(self.amp[None] * np.sin(arg), axis=-1)


def band_limited(
    rng: np.random.Generator, columns: int, rms: float, f_max: float, k: int = 16
) -> Wobble:
    """Random band-limited motion below ``f_max`` (Hz) with the given RMS per column.

    Amplitudes fall as 1/f (handheld motion is mostly slow); exactly band-limited.
    """
    freq = rng.uniform(0.1, f_max, (columns, k))
    amp = 1.0 / freq
    amp *= rms * np.sqrt(2.0 / np.sum(amp**2, axis=1, keepdims=True))
    return Wobble(amp, freq, rng.uniform(0.0, 2.0 * np.pi, (columns, k)))


def envelope(t: Float64[np.ndarray, " N"], m: MotionConfig) -> tuple[np.ndarray, np.ndarray]:
    """Motion envelope e(t) in [0, 1] (0 during the static start) and its integral (s).

    e is the quintic smoothstep over ``ramp_s``, starting two knot spacings after
    ``static_start_s``: a cubic B-spline knot reaches two segments back, so the truth
    spline is then exactly still over the whole static start.
    """
    start = m.static_start_s + 2.0 * m.knot_dt_s
    x = np.clip((t - start) / m.ramp_s, 0.0, 1.0)
    e = x**3 * (10.0 - 15.0 * x + 6.0 * x * x)
    ramp_int = m.ramp_s * (x**6 - 3.0 * x**5 + 2.5 * x**4)
    after = np.maximum(t - start - m.ramp_s, 0.0)
    return e, ramp_int + after


def turn_times(m: MotionConfig, duration_s: float) -> list[float]:
    """Start times (s) of the fast turns."""
    length = math.pi * math.radians(m.turn_angle_deg) / math.radians(m.turn_rate_deg_s)
    out: list[float] = []
    t = m.static_start_s + m.turn_every_s
    while t + length <= duration_s:
        out.append(t)
        t += m.turn_every_s
    return out


def turn_offset(t: Float64[np.ndarray, " N"], m: MotionConfig, starts: list[float]) -> np.ndarray:
    """Yaw offset (rad) of the fast turns: A (1 - cos 2 pi x) / 2, peak rate = turn rate."""
    a = math.radians(m.turn_angle_deg)
    length = math.pi * a / math.radians(m.turn_rate_deg_s)
    out = np.zeros_like(t)
    for t0 in starts:
        x = np.clip((t - t0) / length, 0.0, 1.0)
        out += a * 0.5 * (1.0 - np.cos(2.0 * np.pi * x))
    return out


@dataclass(frozen=True)
class RigMotion:
    """The rig's walk; call ``pose`` for R_WR, p_WR at times in seconds after t0."""

    scene: Scene
    motion: MotionConfig
    rig: RigConfig
    duration_s: float
    pos_wobble: Wobble
    rot_wobble: Wobble
    turns: tuple[float, ...]

    def pose(self, t: Float64[np.ndarray, " N"]) -> tuple[np.ndarray, np.ndarray]:
        """R_WR (N, 3, 3) and p_WR (m, N, 3) at times t (s after the first sample)."""
        m = self.motion
        t = np.asarray(t, dtype=np.float64)
        e, s_int = envelope(t, m)
        xy, heading = path_at(self.scene.path_xy, m.speed_m_s * s_int)
        bob = m.bob_m * np.sin(2.0 * np.pi * m.bob_hz * (t - m.static_start_s)) * e
        z = self.scene.ground(xy) + self.rig.height_m + bob
        p = np.c_[xy, z] + e[:, None] * self.pos_wobble(t)
        rw = e[:, None] * self.rot_wobble(t)  # roll, pitch, yaw wobble (rad)
        yaw = heading + turn_offset(t, m, list(self.turns)) + rw[:, 2]
        zero = np.zeros_like(t)
        r = (
            so3_exp(np.c_[zero, zero, yaw])
            @ so3_exp(np.c_[zero, rw[:, 1], zero])
            @ so3_exp(np.c_[rw[:, 0], zero, zero])
        )
        return r, p


def rig_motion(cfg: SyntheticConfig, scene: Scene, rng: np.random.Generator) -> RigMotion:
    """Draw the random parts of the walk."""
    m = cfg.motion
    return RigMotion(
        scene=scene,
        motion=m,
        rig=cfg.rig,
        duration_s=cfg.duration_s,
        pos_wobble=band_limited(rng, 3, m.random_pos_m, m.random_max_hz),
        rot_wobble=band_limited(rng, 3, math.radians(m.random_rot_deg), m.random_max_hz),
        turns=tuple(turn_times(m, cfg.duration_s)),
    )


def truth_spline(
    cfg: SyntheticConfig, motion: RigMotion, t_bl: Float64[np.ndarray, "4 4"]
) -> Spline:
    """The truth spline of T_WB: knots are T_WR R_RL T_LB at the knot times.

    Knot 0 sits two spacings before the first sample, and the spline extends past
    the last sample, so every sample (and a small clock offset) is inside it.
    """
    dt_ns = round(cfg.motion.knot_dt_s * 1e9)
    n = math.ceil(cfg.duration_s * 1e9 / dt_ns) + 6
    t0_ns = cfg.t0_ns - 2 * dt_ns
    t_rel = (np.arange(n) * dt_ns - 2 * dt_ns) * 1e-9
    r_wr, p_wr = motion.pose(t_rel)
    t_wr = se3_from_rt(r_wr, p_wr)
    t_rl = se3_from_rt(mount_rotation(cfg.rig.mount), np.zeros(3))
    t_lb = se3_inverse(t_bl)
    t_wb = t_wr @ t_rl @ t_lb
    return knots_from_poses(t0_ns, dt_ns, t_wb[:, :3, :3], t_wb[:, :3, 3])
