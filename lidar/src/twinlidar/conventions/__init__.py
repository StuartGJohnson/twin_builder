"""Frames, Lie maps, quaternions and start-up checks (spec Chapter 2).

Only this package converts quaternion orders or composes Lie maps.
"""

from twinlidar.conventions.lie import (
    cross,
    hat,
    rotation_between,
    se3_adjoint,
    se3_exp,
    se3_from_rt,
    se3_inverse,
    se3_log,
    se3_right_jacobian,
    se3_right_jacobian_inverse,
    so3_act,
    so3_coefficients,
    so3_cumulative_product,
    so3_exp,
    so3_log,
    so3_right_jacobian,
    so3_right_jacobian_inverse,
    so3_right_jacobian_transpose_act,
    vee,
)
from twinlidar.conventions.quaternion import (
    gtsam_to_wxyz,
    normalize_wxyz,
    pypose_to_wxyz,
    quat_wxyz_to_rotmat,
    ros_to_wxyz,
    rotmat_to_quat_wxyz,
    wxyz_to_gtsam,
    wxyz_to_pypose,
    wxyz_to_ros,
)

GRAVITY: float = 9.80665  # m/s^2, sec:gravity

__all__ = [
    "GRAVITY",
    "cross",
    "gtsam_to_wxyz",
    "hat",
    "normalize_wxyz",
    "pypose_to_wxyz",
    "quat_wxyz_to_rotmat",
    "ros_to_wxyz",
    "rotation_between",
    "rotmat_to_quat_wxyz",
    "se3_adjoint",
    "se3_exp",
    "se3_from_rt",
    "se3_inverse",
    "se3_log",
    "se3_right_jacobian",
    "se3_right_jacobian_inverse",
    "so3_act",
    "so3_coefficients",
    "so3_cumulative_product",
    "so3_exp",
    "so3_log",
    "so3_right_jacobian",
    "so3_right_jacobian_inverse",
    "so3_right_jacobian_transpose_act",
    "vee",
    "wxyz_to_gtsam",
    "wxyz_to_pypose",
    "wxyz_to_ros",
]
