"""Quaternion conversions, the only place orders and libraries are converted (sec:quaternions).

Internal order is Hamilton (w, x, y, z), unit norm, as in
``gtsam.Rot3.Quaternion(w, x, y, z)``. ROS ``geometry_msgs/Quaternion`` and
PyPose ``SO3`` store (x, y, z, w). The L2 IMU orientation field is never used.
"""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from jaxtyping import Float64

from twinlidar import _libs

GtsamRot3: TypeAlias = Any  # Any: GTSAM ships no type stubs; a gtsam.Rot3


def normalize_wxyz(q: Float64[np.ndarray, "... 4"]) -> Float64[np.ndarray, "... 4"]:
    """Unit-normalise and make w >= 0 (q and -q are the same rotation)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    sign = np.where(q[..., :1] < 0.0, -1.0, 1.0)
    return q * sign


def quat_wxyz_to_rotmat(q: Float64[np.ndarray, "... 4"]) -> Float64[np.ndarray, "... 3 3"]:
    """Rotation matrix of a Hamilton quaternion (w, x, y, z), shape (..., 4) -> (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.empty((*q.shape[:-1], 3, 3), dtype=np.float64)
    out[..., 0, 0] = 1 - 2 * (y * y + z * z)
    out[..., 0, 1] = 2 * (x * y - w * z)
    out[..., 0, 2] = 2 * (x * z + w * y)
    out[..., 1, 0] = 2 * (x * y + w * z)
    out[..., 1, 1] = 1 - 2 * (x * x + z * z)
    out[..., 1, 2] = 2 * (y * z - w * x)
    out[..., 2, 0] = 2 * (x * z - w * y)
    out[..., 2, 1] = 2 * (y * z + w * x)
    out[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def rotmat_to_quat_wxyz(r: Float64[np.ndarray, "... 3 3"]) -> Float64[np.ndarray, "... 4"]:
    """Hamilton quaternion (w, x, y, z) with w >= 0 of rotation matrices (Shepperd's method).

    Picks the largest of w, |x|, |y|, |z| to divide by, so it is accurate for
    every angle including pi. With 4w^2 = 1 + tr and 4x^2 = 1 + 2 m00 - tr (and
    likewise y, z), w^2 >= x^2 iff tr >= m00 and x^2 >= y^2 iff m00 >= m11, so the
    largest of (tr, m00, m11, m22) selects the largest component.

    Args:
        r: rotation matrices, shape (..., 3, 3).

    Returns:
        Unit quaternions, shape (..., 4), w >= 0.
    """
    r = np.asarray(r, dtype=np.float64)
    m00, m11, m22 = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    tr = m00 + m11 + m22
    cand = np.stack([tr, m00, m11, m22], axis=-1)
    case = np.argmax(cand, axis=-1)

    def sq(v: Float64[np.ndarray, "..."]) -> Float64[np.ndarray, "..."]:
        return np.sqrt(np.maximum(v, 0.0))

    q = np.empty((*r.shape[:-2], 4), dtype=np.float64)
    # Case 0: w largest.
    s0 = sq(1.0 + tr) * 2.0
    s0 = np.where(s0 == 0.0, 1.0, s0)
    q0 = np.stack(
        [
            0.25 * s0,
            (r[..., 2, 1] - r[..., 1, 2]) / s0,
            (r[..., 0, 2] - r[..., 2, 0]) / s0,
            (r[..., 1, 0] - r[..., 0, 1]) / s0,
        ],
        axis=-1,
    )
    s1 = sq(1.0 + m00 - m11 - m22) * 2.0
    s1 = np.where(s1 == 0.0, 1.0, s1)
    q1 = np.stack(
        [
            (r[..., 2, 1] - r[..., 1, 2]) / s1,
            0.25 * s1,
            (r[..., 0, 1] + r[..., 1, 0]) / s1,
            (r[..., 0, 2] + r[..., 2, 0]) / s1,
        ],
        axis=-1,
    )
    s2 = sq(1.0 + m11 - m00 - m22) * 2.0
    s2 = np.where(s2 == 0.0, 1.0, s2)
    q2 = np.stack(
        [
            (r[..., 0, 2] - r[..., 2, 0]) / s2,
            (r[..., 0, 1] + r[..., 1, 0]) / s2,
            0.25 * s2,
            (r[..., 1, 2] + r[..., 2, 1]) / s2,
        ],
        axis=-1,
    )
    s3 = sq(1.0 + m22 - m00 - m11) * 2.0
    s3 = np.where(s3 == 0.0, 1.0, s3)
    q3 = np.stack(
        [
            (r[..., 1, 0] - r[..., 0, 1]) / s3,
            (r[..., 0, 2] + r[..., 2, 0]) / s3,
            (r[..., 1, 2] + r[..., 2, 1]) / s3,
            0.25 * s3,
        ],
        axis=-1,
    )
    c = case[..., None]
    q = np.where(c == 0, q0, np.where(c == 1, q1, np.where(c == 2, q2, q3)))
    return normalize_wxyz(q)


def wxyz_to_xyzw(q: Float64[np.ndarray, "... 4"]) -> Float64[np.ndarray, "... 4"]:
    """Internal (w, x, y, z) to ROS / PyPose storage order (x, y, z, w)."""
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([q[..., 1:], q[..., :1]], axis=-1)


def xyzw_to_wxyz(q: Float64[np.ndarray, "... 4"]) -> Float64[np.ndarray, "... 4"]:
    """ROS / PyPose storage order (x, y, z, w) to internal (w, x, y, z)."""
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([q[..., 3:], q[..., :3]], axis=-1)


def ros_to_wxyz(q_ros: Float64[np.ndarray, "... 4"]) -> Float64[np.ndarray, "... 4"]:
    """``geometry_msgs/Quaternion`` fields (x, y, z, w) to internal order."""
    return xyzw_to_wxyz(q_ros)


def wxyz_to_ros(q: Float64[np.ndarray, "... 4"]) -> Float64[np.ndarray, "... 4"]:
    """Internal order to ``geometry_msgs/Quaternion`` fields (x, y, z, w)."""
    return wxyz_to_xyzw(q)


def pypose_to_wxyz(q_pp: Float64[np.ndarray, "... 4"]) -> Float64[np.ndarray, "... 4"]:
    """PyPose ``SO3`` storage (x, y, z, w) to internal order."""
    return xyzw_to_wxyz(q_pp)


def wxyz_to_pypose(q: Float64[np.ndarray, "... 4"]) -> Float64[np.ndarray, "... 4"]:
    """Internal order to PyPose ``SO3`` storage (x, y, z, w)."""
    return wxyz_to_xyzw(q)


def wxyz_to_gtsam(q: Float64[np.ndarray, "4"]) -> GtsamRot3:
    """Internal quaternion to ``gtsam.Rot3`` (constructor takes w, x, y, z)."""
    qn = normalize_wxyz(q)
    return _libs.gtsam().Rot3.Quaternion(float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3]))


def gtsam_to_wxyz(rot: GtsamRot3) -> Float64[np.ndarray, "4"]:
    """``gtsam.Rot3`` to internal quaternion (w, x, y, z), w >= 0."""
    return rotmat_to_quat_wxyz(np.asarray(rot.matrix(), dtype=np.float64))
