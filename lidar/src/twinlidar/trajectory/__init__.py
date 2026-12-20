"""Continuous-time trajectory (spec Chapter 4): spline, residuals, factors and fitting."""

from twinlidar.trajectory.config import TrajectoryConfig, load_trajectory_config
from twinlidar.trajectory.io import Trajectory, bias_at, load_trajectory, save_trajectory
from twinlidar.trajectory.residuals import (
    BiasKnots,
    ImuResidual,
    PoseResidual,
    SmoothnessResidual,
    WorldPoint,
    accel_residual,
    gyro_residual,
    knot_smoothness_residual,
    pose_residual,
    world_point,
)
from twinlidar.trajectory.spline import (
    Spline,
    SplineJacobians,
    SplineState,
    cumulative_basis,
    evaluate,
    evaluate_with_jacobians,
    knots_from_poses,
    segment,
)

__all__ = [
    "BiasKnots",
    "ImuResidual",
    "PoseResidual",
    "SmoothnessResidual",
    "Spline",
    "SplineJacobians",
    "SplineState",
    "Trajectory",
    "TrajectoryConfig",
    "WorldPoint",
    "accel_residual",
    "bias_at",
    "cumulative_basis",
    "evaluate",
    "evaluate_with_jacobians",
    "gyro_residual",
    "knot_smoothness_residual",
    "knots_from_poses",
    "load_trajectory",
    "load_trajectory_config",
    "pose_residual",
    "save_trajectory",
    "segment",
    "world_point",
]
