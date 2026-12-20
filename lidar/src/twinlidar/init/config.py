"""Initialiser configuration records; defaults in ``configs/init.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from twinlidar.config import DEFAULT_CONFIG_DIR, load_stage_config


@dataclass(frozen=True)
class MapConfig:
    voxel_m: float
    min_points: int
    max_thickness_m: float
    min_extent_fraction: float


@dataclass(frozen=True)
class WindowConfig:
    length_s: float
    step_s: float
    fixed_knots: int
    subsample_m: float
    gate_first_m: float
    gate_m: float
    huber_c: float
    rounds: int
    sigma_map_m: float
    sigma_r_m: float
    sigma_perp_rad: float
    lm_max_iterations: int
    seed: int


@dataclass(frozen=True)
class QualityConfig:
    min_inlier_fraction: float
    max_point_rms: float
    min_degeneracy_ratio: float
    max_jump_m: float
    max_jump_deg: float


@dataclass(frozen=True)
class BodyPass2Config:
    enabled: bool
    min_delay_s: float
    max_delay_s: float
    min_testable: int
    min_contradicted: float
    ray_cell_m: float
    ray_sweep_s: float
    margin_m: float
    rerun_mask_change: float


@dataclass(frozen=True)
class InitConfig:
    map: MapConfig
    window: WindowConfig
    quality: QualityConfig
    body_pass2: BodyPass2Config


def load_init_config(
    override: Path | None = None, config_dir: Path = DEFAULT_CONFIG_DIR
) -> InitConfig:
    """Load the initialiser defaults, with an optional override file."""
    return load_stage_config(InitConfig, "init", override, config_dir)
