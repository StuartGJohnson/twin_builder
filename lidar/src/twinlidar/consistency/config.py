"""Global consistency configuration records; defaults in ``configs/consistency.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from twinlidar.config import DEFAULT_CONFIG_DIR, load_stage_config


@dataclass(frozen=True)
class SegmentsConfig:
    length_s: float
    min_s: float
    max_s: float


@dataclass(frozen=True)
class OdometryEdgeConfig:
    sigma_rot_deg: float
    sigma_pos_m: float
    reference_s: float
    suspect_scale: float


@dataclass(frozen=True)
class OverlapConfig:
    voxel_m: float
    min_ratio: float
    margin_m: float


@dataclass(frozen=True)
class RegistrationConfig:
    local_voxel_m: float
    gicp_max_points: int
    global_voxel_m: float
    inlier_m: float
    min_inlier_fraction: float
    max_rms_m: float
    gicp_max_correspondence_m: float
    gicp_max_iterations: int
    gicp_neighbours: int
    info_scale: float


@dataclass(frozen=True)
class GlobalSearchConfig:
    fpfh_normal_radius_m: float
    fpfh_normal_max_nn: int
    fpfh_feature_radius_m: float
    fpfh_feature_max_nn: int
    tau_z_m: float
    tau_d_m: float
    min_separation_m: float
    inlier_m: float
    confidence: float
    max_draws: int
    distinct_yaw_deg: float
    distinct_m: float
    keep: int
    min_prefilter_pairs: int
    seed: int


@dataclass(frozen=True)
class GraphConfig:
    tls_c2: float


@dataclass(frozen=True)
class FreeSpaceConfig:
    surfel_voxel_m: float
    surfel_min_points: int
    surfel_radius_m: float
    surfel_max_thickness_m: float
    surfel_min_extent_fraction: float
    margin_floor_m: float
    max_range_m: float
    max_incidence_deg: float
    max_violation_rate: float
    max_rounds: int
    min_reach_rays: int
    ray_cell_m: float


@dataclass(frozen=True)
class OutputConfig:
    sample_hz: float


@dataclass(frozen=True)
class ConsistencyConfig:
    segments: SegmentsConfig
    odometry: OdometryEdgeConfig
    overlap: OverlapConfig
    registration: RegistrationConfig
    global_search: GlobalSearchConfig
    graph: GraphConfig
    free_space: FreeSpaceConfig
    output: OutputConfig


def load_consistency_config(
    override: Path | None = None, config_dir: Path = DEFAULT_CONFIG_DIR
) -> ConsistencyConfig:
    """Load the consistency defaults, with an optional override file."""
    return load_stage_config(ConsistencyConfig, "consistency", override, config_dir)
