"""L2 scan pattern and return timing (sec:synthetic, Scan pattern; eq:l2-geometry).

Returns are emitted at ``point_rate_hz`` in packets of ``packet_size``. Within a
packet the mirror angle alpha advances by a fixed step per return and the
horizontal angle theta turns continuously at ``horizontal_rev_s``. Measured on the
reference bag: one packet sweeps alpha through about 178 deg (0.592 deg per
return), so the beam rises from near the horizon over the zenith and down the
other side, and consecutive packets start about 7 deg further round in theta.

Each packet's ``time_increment`` overshoots slightly (uniform up to
``increment_overshoot_max``), so its last returns are stamped after the next
packet starts: the backward steps at packet boundaries seen on real data
(sec:point-time, Ordering). The stamped times are what the pipeline sees; rays are
cast at those times (plus the clock offset), so the overshoot is a timing
ambiguity of the recording, not an error of the truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar.synthetic.config import ScanConfig


@dataclass(frozen=True)
class ScanTimes:
    """Every emitted ray of a recording, in emission order.

    Attributes:
        packet: packet index of each ray, shape (N,).
        j: index of the ray within its packet, shape (N,).
        t_s: stamped lidar time (s after the first sample, real scale), shape (N,).
        packet_start_s: start time of each packet (s), shape (P,).
        increment_s: each packet's time increment (s, real scale), shape (P,).
    """

    packet: Int64[np.ndarray, " N"]
    j: Int64[np.ndarray, " N"]
    t_s: Float64[np.ndarray, " N"]
    packet_start_s: Float64[np.ndarray, " P"]
    increment_s: Float64[np.ndarray, " P"]


def scan_times(scan: ScanConfig, duration_s: float, rng: np.random.Generator) -> ScanTimes:
    """Packets of ``packet_size`` rays covering ``duration_s`` (whole packets only)."""
    period = scan.packet_size / scan.point_rate_hz
    n_packets = math.floor(duration_s / period + 1e-9)
    over = rng.uniform(0.0, scan.increment_overshoot_max, n_packets)
    inc = period / scan.packet_size * (1.0 + over)
    start = np.arange(n_packets) * period
    packet = np.repeat(np.arange(n_packets, dtype=np.int64), scan.packet_size)
    j = np.tile(np.arange(scan.packet_size, dtype=np.int64), n_packets)
    t = start[packet] + j * inc[packet]
    return ScanTimes(packet=packet, j=j, t_s=t, packet_start_s=start, increment_s=inc)


def scan_angles(
    scan: ScanConfig, t_s: Float64[np.ndarray, " N"], j: Int64[np.ndarray, " N"]
) -> tuple[Float64[np.ndarray, " N"], Float64[np.ndarray, " N"]]:
    """Horizontal angle theta and mirror angle alpha (rad) of each ray."""
    theta = 2.0 * np.pi * scan.horizontal_rev_s * t_s
    alpha = np.radians(scan.alpha_start_deg + scan.alpha_step_deg * j.astype(np.float64))
    return theta, alpha


def l2_rays(
    scan: ScanConfig, theta: Float64[np.ndarray, " N"], alpha: Float64[np.ndarray, " N"]
) -> tuple[Float64[np.ndarray, "N 3"], Float64[np.ndarray, "N 3"]]:
    """Ray origin and unit direction in L of each return (eq:l2-geometry).

    eq:l2-geometry is affine in the range r: x_L = o(theta) + r u(theta, alpha) with
    o = (cos theta d_b, sin theta d_b, d_a) and u = Rz(theta) (a1, b1, c1), where
    A = a1 r + d_b, B = b1 r, C = c1 r. (a1, b1, c1) is a unit vector for any
    beta, xi.
    """
    cb, sb = math.cos(scan.beta_rad), math.sin(scan.beta_rad)
    cx, sx = math.cos(scan.xi_rad), math.sin(scan.xi_rad)
    sa, ca = np.sin(alpha), np.cos(alpha)
    a1 = -cb * sx + sb * cx * sa
    b1 = ca * cx
    c1 = sb * sx + cb * cx * sa
    ct, st = np.cos(theta), np.sin(theta)
    u = np.c_[ct * a1 - st * b1, st * a1 + ct * b1, c1]
    o = np.c_[ct * scan.d_b_m, st * scan.d_b_m, np.full_like(theta, scan.d_a_m)]
    return o, u


def raw_range_mm(scan: ScanConfig, r_m: Float64[np.ndarray, " N"]) -> Float64[np.ndarray, " N"]:
    """Integer raw range m (mm) reported for range r (m), where r = s_r (m + b_r) / 1000."""
    return np.rint(r_m * 1000.0 / scan.range_scale - scan.range_bias_mm)


def range_from_raw(scan: ScanConfig, m_mm: Float64[np.ndarray, " N"]) -> Float64[np.ndarray, " N"]:
    """Range (m) from the raw range (mm), as the SDK computes it."""
    return scan.range_scale * (m_mm + scan.range_bias_mm) / 1000.0
