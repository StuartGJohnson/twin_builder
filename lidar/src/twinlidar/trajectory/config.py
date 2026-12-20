"""Trajectory configuration records; defaults in ``configs/trajectory.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from twinlidar.config import DEFAULT_CONFIG_DIR, load_stage_config


@dataclass(frozen=True)
class KnotsConfig:
    dt_s: float
    bias_dt_s: float


@dataclass(frozen=True)
class ImuNoiseConfig:
    gyro_density: float
    acc_density: float
    gyro_bias_walk: float
    acc_bias_walk: float


@dataclass(frozen=True)
class PriorsConfig:
    gauge_tilt_sigma_rad: float
    gauge_yaw_sigma_rad: float
    gauge_position_sigma_m: float
    extrinsic_rotation_sigma_deg: float
    extrinsic_translation_sigma_m: float
    clock_offset_sigma_s: float


@dataclass(frozen=True)
class FitConfig:
    pose_rotation_sigma_rad: float
    pose_translation_sigma_m: float
    max_iterations: int
    relative_error_tol: float
    smooth_rot_sigma_rad_s2: float
    smooth_acc_sigma_m_s2: float
    imu_gap_flag_s: float


@dataclass(frozen=True)
class TrajectoryConfig:
    knots: KnotsConfig
    imu_noise: ImuNoiseConfig
    priors: PriorsConfig
    fit: FitConfig


def load_trajectory_config(
    override: Path | None = None, config_dir: Path = DEFAULT_CONFIG_DIR
) -> TrajectoryConfig:
    """Load the trajectory defaults, with an optional override file."""
    return load_stage_config(TrajectoryConfig, "trajectory", override, config_dir)
