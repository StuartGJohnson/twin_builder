"""Synthetic generator configuration records; defaults in ``configs/synthetic.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from twinlidar.config import DEFAULT_CONFIG_DIR, load_stage_config


@dataclass(frozen=True)
class RigConfig:
    mount: str
    height_m: float


@dataclass(frozen=True)
class OperatorConfig:
    enabled: bool
    axis_mast: bool
    sway_m: float
    sway_deg: float
    sway_max_hz: float


@dataclass(frozen=True)
class MotionConfig:
    knot_dt_s: float
    static_start_s: float
    speed_m_s: float
    ramp_s: float
    random_max_hz: float
    random_pos_m: float
    random_rot_deg: float
    bob_hz: float
    bob_m: float
    turn_rate_deg_s: float
    turn_angle_deg: float
    turn_every_s: float


@dataclass(frozen=True)
class ScanConfig:
    point_rate_hz: float
    packet_size: int
    packets_per_cloud: int
    horizontal_rev_s: float
    alpha_start_deg: float
    alpha_step_deg: float
    increment_overshoot_max: float
    beta_rad: float
    xi_rad: float
    d_a_m: float
    d_b_m: float
    range_scale: float
    range_bias_mm: float


@dataclass(frozen=True)
class ReturnsConfig:
    sigma_r_m: float
    sigma_perp_rad: float
    max_range_high_m: float
    max_range_low_m: float
    footprint_rad: float
    mixed_jump_m: float
    intensity_ref_m: float


@dataclass(frozen=True)
class ImuConfig:
    rate_hz: float
    gyro_noise_density: float
    acc_noise_density: float
    gyro_bias_walk: float
    acc_bias_walk: float
    gyro_bias0: tuple[float, float, float]
    acc_bias0: tuple[float, float, float]
    bias_knot_dt_s: float
    gravity_m_s2: float


@dataclass(frozen=True)
class ExtrinsicConfig:
    p_BL_m: tuple[float, float, float]


@dataclass(frozen=True)
class FaultsConfig:
    clock_offset_s: float
    hardware_clock: bool
    hardware_scale: float
    hardware_behind_s: float
    transport: bool
    delay_mean_s: float
    stall_probability: float
    stall_min_s: float
    stall_max_s: float
    packet_gaps_s: tuple[float, ...]
    packet_gap_s: float
    ghost: bool
    ghost_start_s: float
    ghost_duration_s: float
    ghost_offset_m: tuple[float, float]
    ghost_rotation_deg: tuple[float, float]
    moving_object: bool
    moving_speed_m_s: float


@dataclass(frozen=True)
class OutputConfig:
    bag: bool


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int
    scene: str
    duration_s: float
    t0_ns: int
    rig: RigConfig
    operator: OperatorConfig
    motion: MotionConfig
    scan: ScanConfig
    returns: ReturnsConfig
    imu: ImuConfig
    extrinsic: ExtrinsicConfig
    faults: FaultsConfig
    output: OutputConfig


def load_synthetic_config(
    override: Path | None = None, config_dir: Path = DEFAULT_CONFIG_DIR
) -> SyntheticConfig:
    """Load the synthetic defaults, with an optional override file."""
    return load_stage_config(SyntheticConfig, "synthetic", override, config_dir)
