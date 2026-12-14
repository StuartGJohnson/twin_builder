"""Ingest configuration records; defaults in ``configs/ingest.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from twinlidar.config import DEFAULT_CONFIG_DIR, load_stage_config


@dataclass(frozen=True)
class TopicsConfig:
    cloud: str
    imu: str


@dataclass(frozen=True)
class RangesConfig:
    min_m: float
    max_m: float


@dataclass(frozen=True)
class ExtrinsicConfig:
    p_BL_m: tuple[float, float, float]


@dataclass(frozen=True)
class ClockConfig:
    fit_messages: str
    scale_agreement: float
    window_s: float
    envelope_probe_s: float
    envelope_drift_max_s: float
    reset_jump_s: float
    reorder_max_s: float
    assign_min_delay_s: float
    assign_max_delay_s: float
    assign_agree_s: float
    assign_span_margin_s: float
    piece_min_hw_s: float
    piece_line_tol_s: float
    unassigned_max_fraction: float


@dataclass(frozen=True)
class OrderingConfig:
    max_backward_s: float
    packet_size: int
    boundary_slot_tolerance: int
    drop_max_fraction: float
    step_tolerance: float


@dataclass(frozen=True)
class HealthConfig:
    nominal_point_rate_hz: float
    nominal_imu_rate_hz: float
    min_rate_fraction: float
    max_gap_s: float
    edge_allowance_s: float
    imu_rate_stability: float


@dataclass(frozen=True)
class ImuCalibrationConfig:
    file: str
    min_pose_s: float
    min_poses: int
    pose_norm_fraction: float
    max_residual_rms_m_s2: float


@dataclass(frozen=True)
class StaticStartConfig:
    window_s: float
    n_subwindows: int
    eps_gyro_rad_s: float
    eps_acc_m_s2: float
    max_norm_fraction: float
    max_gap_s: float
    fallback_duration_s: float
    gravity_m_s2: float


@dataclass(frozen=True)
class BodyMaskConfig:
    enabled: bool
    voxel_m: float
    radius_m: float
    window_s: float
    min_hits: int
    chunk_s: float
    min_pairs: int
    min_score: float
    max_free: float
    informative_factor: float
    min_fit_points: int
    line_ratio: float
    sigma_n_min_rad: float
    guard_band_factor: float
    guard_shell_m: float
    guard_support_radius_m: float
    guard_support_fraction: float
    guard_coplanar_deg: float
    inherit_fraction: float
    max_imu_gap_s: float
    rig_boxes: tuple[tuple[float, float, float, float, float, float], ...]


@dataclass(frozen=True)
class IngestConfig:
    topics: TopicsConfig
    ranges: RangesConfig
    extrinsic: ExtrinsicConfig
    clock: ClockConfig
    ordering: OrderingConfig
    health: HealthConfig
    imu_calibration: ImuCalibrationConfig
    static_start: StaticStartConfig
    body_mask: BodyMaskConfig


def load_ingest_config(
    override: Path | None = None, config_dir: Path = DEFAULT_CONFIG_DIR
) -> IngestConfig:
    """Load the ingest defaults, with an optional override file."""
    return load_stage_config(IngestConfig, "ingest", override, config_dir)
