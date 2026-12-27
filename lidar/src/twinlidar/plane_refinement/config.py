"""Plane refinement configuration records; defaults in ``configs/plane_refinement.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from twinlidar.config import DEFAULT_CONFIG_DIR, load_stage_config


@dataclass(frozen=True)
class VoxelsConfig:
    root_m: tuple[float, ...]
    subdivisions: int
    min_points: int
    kappa: float
    min_extent_fraction: float
    grid_offset_m: float


@dataclass(frozen=True)
class AssociationConfig:
    gate_sigma: float
    max_incidence_deg: float
    max_per_group: int
    huber_knee_sigma: float
    seed: int


@dataclass(frozen=True)
class VotesConfig:
    subcell_m: float
    ray_cell_m: float
    margin_floor_m: float
    max_through_fraction: float
    min_through: int
    every_rounds: int
    bad_segment_share: float
    bad_segment_flagged: float


@dataclass(frozen=True)
class ScheduleConfig:
    lm_iterations: int
    max_rounds: int
    stop_m: float
    stop_deg: float


@dataclass(frozen=True)
class CalibrationConfig:
    enabled: bool
    min_excitation_rad2_s: float


@dataclass(frozen=True)
class PlaneRefinementConfig:
    voxels: VoxelsConfig
    association: AssociationConfig
    free_space: VotesConfig
    schedule: ScheduleConfig
    calibration: CalibrationConfig


def load_plane_refinement_config(
    override: Path | None = None, config_dir: Path = DEFAULT_CONFIG_DIR
) -> PlaneRefinementConfig:
    """Load the plane refinement defaults, with an optional override file."""
    return load_stage_config(PlaneRefinementConfig, "plane_refinement", override, config_dir)
