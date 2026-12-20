"""SO(3) and SE(3) maps in the conventions of spec Chapter 2 (sec:lie).

Tangent vectors of SE(3) are ordered rotation first, xi = [phi; rho] (rad, m),
as in GTSAM. Perturbations are on the right (eq:right-perturbation). Poses are
4x4 homogeneous matrices T_AB mapping coordinates in B to A (eq:transform).

Every function is vectorised over leading dimensions: a ``...`` in a shape means
any number of batch dimensions, including none.

Numerics: the closed-form coefficients lose precision for small angles through
cancellation, so below ``_SMALL_ANGLE`` rad their Taylor series (to fourth order,
truncation error below 1e-16) is used instead. This is the same mathematics as
the spec's eq:right-jacobian with its series rule, evaluated more accurately.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float64

_SMALL_ANGLE: float = 1e-2  # rad; series below, closed form above.


def hat(v: Float64[np.ndarray, "... 3"]) -> Float64[np.ndarray, "... 3 3"]:
    """Skew-symmetric matrix [v]x with [v]x b = v x b (sec:lie).

    Args:
        v: vectors, shape (..., 3), any unit.

    Returns:
        Matrices of shape (..., 3, 3).
    """
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros((*v.shape[:-1], 3, 3), dtype=np.float64)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    out[..., 0, 1] = -z
    out[..., 0, 2] = y
    out[..., 1, 0] = z
    out[..., 1, 2] = -x
    out[..., 2, 0] = -y
    out[..., 2, 1] = x
    return out


def vee(m: Float64[np.ndarray, "... 3 3"]) -> Float64[np.ndarray, "... 3"]:
    """Inverse of :func:`hat` for skew-symmetric input, shape (..., 3, 3) -> (..., 3)."""
    m = np.asarray(m, dtype=np.float64)
    return np.stack([m[..., 2, 1], m[..., 0, 2], m[..., 1, 0]], axis=-1)


def _angle(phi: Float64[np.ndarray, "... 3"]) -> Float64[np.ndarray, "..."]:
    return np.linalg.norm(phi, axis=-1)


def _coefficients(
    theta: Float64[np.ndarray, "..."],
) -> tuple[Float64[np.ndarray, "..."], Float64[np.ndarray, "..."], Float64[np.ndarray, "..."]]:
    """Return A = sin(t)/t, B = (1-cos t)/t^2, C = (t-sin t)/t^3, stable for all t >= 0."""
    small = theta < _SMALL_ANGLE
    t = np.where(small, 1.0, theta)  # placeholder avoids division by zero
    t2s = theta * theta
    a_series = 1.0 - t2s / 6.0 + t2s * t2s / 120.0
    b_series = 0.5 - t2s / 24.0 + t2s * t2s / 720.0
    c_series = 1.0 / 6.0 - t2s / 120.0 + t2s * t2s / 5040.0
    half_sin = np.sin(0.5 * t)
    a_closed = np.sin(t) / t
    b_closed = 2.0 * half_sin * half_sin / (t * t)
    c_closed = (t - np.sin(t)) / (t * t * t)
    return (
        np.where(small, a_series, a_closed),
        np.where(small, b_series, b_closed),
        np.where(small, c_series, c_closed),
    )


def so3_exp(phi: Float64[np.ndarray, "... 3"]) -> Float64[np.ndarray, "... 3 3"]:
    """Exp map of SO(3) (Rodrigues), sec:lie.

    Args:
        phi: rotation vectors (rad), shape (..., 3).

    Returns:
        Rotation matrices, shape (..., 3, 3).
    """
    phi = np.asarray(phi, dtype=np.float64)
    a, b, _ = _coefficients(_angle(phi))
    k = hat(phi)
    eye = np.broadcast_to(np.eye(3), k.shape)
    return eye + a[..., None, None] * k + b[..., None, None] * (k @ k)


def so3_log(r: Float64[np.ndarray, "... 3 3"]) -> Float64[np.ndarray, "... 3"]:
    """Log map of SO(3), sec:lie. Returns phi with |phi| in [0, pi].

    Computed through the unit quaternion, which stays accurate both near 0 and
    near pi (where the trace formula loses the axis).

    Args:
        r: rotation matrices, shape (..., 3, 3).

    Returns:
        Rotation vectors (rad), shape (..., 3).
    """
    # Local import: quaternion depends on this module's hat-free helpers only.
    from twinlidar.conventions.quaternion import rotmat_to_quat_wxyz

    q = rotmat_to_quat_wxyz(r)  # w >= 0
    w = q[..., 0]
    v = q[..., 1:]
    n = np.linalg.norm(v, axis=-1)
    small = n < 1e-8
    n_safe = np.where(small, 1.0, n)
    w_safe = np.where(small, w, 1.0)
    # theta = 2 atan2(n, w); phi = theta * v / n. Series 2/w (1 - n^2/(3 w^2)) for small n.
    factor_closed = 2.0 * np.arctan2(n_safe, w) / n_safe
    factor_series = 2.0 / w_safe * (1.0 - n * n / (3.0 * w_safe * w_safe))
    factor = np.where(small, factor_series, factor_closed)
    return factor[..., None] * v


def so3_right_jacobian(phi: Float64[np.ndarray, "... 3"]) -> Float64[np.ndarray, "... 3 3"]:
    """Right Jacobian J_r of SO(3), eq:right-jacobian.

    Satisfies Exp(phi + dphi) ~= Exp(phi) Exp(J_r(phi) dphi).

    Args:
        phi: rotation vectors (rad), shape (..., 3).

    Returns:
        Matrices, shape (..., 3, 3).
    """
    phi = np.asarray(phi, dtype=np.float64)
    _, b, c = _coefficients(_angle(phi))
    k = hat(phi)
    eye = np.broadcast_to(np.eye(3), k.shape)
    return eye - b[..., None, None] * k + c[..., None, None] * (k @ k)


def so3_coefficients(
    phi: Float64[np.ndarray, "... 3"],
) -> tuple[Float64[np.ndarray, "..."], Float64[np.ndarray, "..."], Float64[np.ndarray, "..."]]:
    """A = sin t / t, B = (1 - cos t) / t^2, C = (t - sin t) / t^3 of |phi| = t, stable.

    Exp(phi) = I + A [phi]x + B [phi]x^2 and J_r(phi) = I - B [phi]x + C [phi]x^2.
    """
    return _coefficients(_angle(np.asarray(phi, dtype=np.float64)))


def cross(
    a: Float64[np.ndarray, "... 3"], b: Float64[np.ndarray, "... 3"]
) -> Float64[np.ndarray, "... 3"]:
    """a x b, vectorised (several times faster than np.cross on (N, 3) arrays)."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


def so3_act(
    phi: Float64[np.ndarray, "... 3"], v: Float64[np.ndarray, "... 3"]
) -> Float64[np.ndarray, "... 3"]:
    """Exp(phi) v without forming the matrix (Rodrigues), vectorised.

    Exp(phi) v = v + A (phi x v) + B phi x (phi x v), A = sin t / t, B = (1 - cos t) / t^2.
    """
    phi = np.asarray(phi, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    a, b, _ = _coefficients(_angle(phi))
    pv = cross(phi, v)
    return v + a[..., None] * pv + b[..., None] * cross(phi, pv)


def so3_right_jacobian_transpose_act(
    phi: Float64[np.ndarray, "... 3"], v: Float64[np.ndarray, "... 3"]
) -> Float64[np.ndarray, "... 3"]:
    """J_r(phi)^T v without forming the matrix: v + B (phi x v) + C phi x (phi x v)."""
    phi = np.asarray(phi, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    _, b, c = _coefficients(_angle(phi))
    pv = cross(phi, v)
    return v + b[..., None] * pv + c[..., None] * cross(phi, pv)


def _so3_left_jacobian(phi: Float64[np.ndarray, "... 3"]) -> Float64[np.ndarray, "... 3 3"]:
    """Left Jacobian J_l(phi) = J_r(-phi); the V matrix of the SE(3) Exp map."""
    return so3_right_jacobian(-np.asarray(phi, dtype=np.float64))


def _so3_left_jacobian_inverse(
    phi: Float64[np.ndarray, "... 3"],
) -> Float64[np.ndarray, "... 3 3"]:
    """J_l(phi)^-1 = I - 1/2 [phi]x + D [phi]x^2, D = (1 - (t/2) cot(t/2)) / t^2."""
    phi = np.asarray(phi, dtype=np.float64)
    theta = _angle(phi)
    small = theta < _SMALL_ANGLE
    t = np.where(small, 1.0, theta)
    t2s = theta * theta
    half = 0.5 * t
    d_closed = (1.0 - half * np.cos(half) / np.sin(half)) / (t * t)
    d_series = 1.0 / 12.0 + t2s / 720.0 + t2s * t2s / 30240.0
    d = np.where(small, d_series, d_closed)
    k = hat(phi)
    eye = np.broadcast_to(np.eye(3), k.shape)
    return eye - 0.5 * k + d[..., None, None] * (k @ k)


def so3_right_jacobian_inverse(
    phi: Float64[np.ndarray, "... 3"],
) -> Float64[np.ndarray, "... 3 3"]:
    """Inverse right Jacobian of SO(3) (sec:point-jacobians).

    J_r^-1(phi) = I + 1/2 [phi]x + (1/t^2 - (1 + cos t) / (2 t sin t)) [phi]x^2, which is
    J_l^-1(-phi). Accurate for t in [0, pi]; the coefficient uses cot(t/2), finite at pi.

    Args:
        phi: rotation vectors (rad), shape (..., 3).

    Returns:
        Matrices, shape (..., 3, 3).
    """
    return _so3_left_jacobian_inverse(-np.asarray(phi, dtype=np.float64))


_Q_SMALL_ANGLE: float = 1e-1  # rad; the Q coefficients cancel to fifth order.


def _se3_q(
    phi: Float64[np.ndarray, "... 3"], rho: Float64[np.ndarray, "... 3"]
) -> Float64[np.ndarray, "... 3 3"]:
    """The Q(phi, rho) block of the SE(3) left Jacobian (Barfoot, State Estimation, 7.86).

    J_l([phi; rho]) = [[J_l(phi), 0], [Q, J_l(phi)]] in rotation-first ordering.
    """
    theta = _angle(phi)
    small = theta < _Q_SMALL_ANGLE
    t = np.where(small, 1.0, theta)
    t2s = theta * theta
    c1_series = 1.0 / 6.0 - t2s / 120.0 + t2s * t2s / 5040.0
    c2_series = 1.0 / 24.0 - t2s / 720.0 + t2s * t2s / 40320.0
    c3_series = 1.0 / 120.0 - t2s / 2520.0 + t2s * t2s / 120960.0
    s, c = np.sin(t), np.cos(t)
    c1_closed = (t - s) / t**3
    c2_closed = (t * t + 2.0 * c - 2.0) / (2.0 * t**4)
    c3_closed = (2.0 * t - 3.0 * s + t * c) / (2.0 * t**5)
    c1 = np.where(small, c1_series, c1_closed)[..., None, None]
    c2 = np.where(small, c2_series, c2_closed)[..., None, None]
    c3 = np.where(small, c3_series, c3_closed)[..., None, None]
    p = hat(phi)
    r = hat(rho)
    pr = p @ r
    rp = r @ p
    prp = pr @ p
    pp = p @ p
    return (
        0.5 * r
        + c1 * (pr + rp + prp)
        + c2 * (pp @ r + rp @ p - 3.0 * prp)
        + c3 * (prp @ p + pp @ r @ p)
    )


def se3_right_jacobian(xi: Float64[np.ndarray, "... 6"]) -> Float64[np.ndarray, "... 6 6"]:
    """Right Jacobian of SE(3), rotation-first ordering (sec:lie).

    Satisfies Exp(xi + dxi) ~= Exp(xi) Exp(J_r(xi) dxi); J_r(xi) = J_l(-xi).

    Args:
        xi: tangent vectors [phi; rho] (rad; m), shape (..., 6).

    Returns:
        Matrices, shape (..., 6, 6).
    """
    xi = -np.asarray(xi, dtype=np.float64)
    phi, rho = xi[..., :3], xi[..., 3:]
    jl = _so3_left_jacobian(phi)
    out = np.zeros((*xi.shape[:-1], 6, 6), dtype=np.float64)
    out[..., :3, :3] = jl
    out[..., 3:, 3:] = jl
    out[..., 3:, :3] = _se3_q(phi, rho)
    return out


def se3_right_jacobian_inverse(
    xi: Float64[np.ndarray, "... 6"],
) -> Float64[np.ndarray, "... 6 6"]:
    """Inverse right Jacobian of SE(3): Log(Exp(xi) Exp(d)) ~= xi + J_r^-1(xi) d.

    Block inverse of [[J, 0], [Q, J]]: [[J^-1, 0], [-J^-1 Q J^-1, J^-1]].

    Args:
        xi: tangent vectors [phi; rho] (rad; m), shape (..., 6).

    Returns:
        Matrices, shape (..., 6, 6).
    """
    xi = -np.asarray(xi, dtype=np.float64)
    phi, rho = xi[..., :3], xi[..., 3:]
    ji = _so3_left_jacobian_inverse(phi)
    out = np.zeros((*xi.shape[:-1], 6, 6), dtype=np.float64)
    out[..., :3, :3] = ji
    out[..., 3:, 3:] = ji
    out[..., 3:, :3] = -ji @ _se3_q(phi, rho) @ ji
    return out


def se3_exp(xi: Float64[np.ndarray, "... 6"]) -> Float64[np.ndarray, "... 4 4"]:
    """Exp map of SE(3) with xi = [phi; rho] (rad; m), sec:lie.

    Args:
        xi: tangent vectors, rotation first, shape (..., 6).

    Returns:
        Homogeneous transforms, shape (..., 4, 4).
    """
    xi = np.asarray(xi, dtype=np.float64)
    phi = xi[..., :3]
    rho = xi[..., 3:]
    out = np.zeros((*xi.shape[:-1], 4, 4), dtype=np.float64)
    out[..., :3, :3] = so3_exp(phi)
    out[..., :3, 3] = np.einsum("...ij,...j->...i", _so3_left_jacobian(phi), rho)
    out[..., 3, 3] = 1.0
    return out


def se3_log(t: Float64[np.ndarray, "... 4 4"]) -> Float64[np.ndarray, "... 6"]:
    """Log map of SE(3), returning xi = [phi; rho] (rad; m), sec:lie.

    Args:
        t: homogeneous transforms, shape (..., 4, 4).

    Returns:
        Tangent vectors, rotation first, shape (..., 6).
    """
    t = np.asarray(t, dtype=np.float64)
    phi = so3_log(t[..., :3, :3])
    rho = np.einsum("...ij,...j->...i", _so3_left_jacobian_inverse(phi), t[..., :3, 3])
    return np.concatenate([phi, rho], axis=-1)


def se3_adjoint(t: Float64[np.ndarray, "... 4 4"]) -> Float64[np.ndarray, "... 6 6"]:
    """Adjoint Ad_T = [[R, 0], [[p]x R, R]] in rotation-first ordering, sec:lie.

    Satisfies T Exp(xi) T^-1 = Exp(Ad_T xi).

    Args:
        t: homogeneous transforms, shape (..., 4, 4).

    Returns:
        Matrices, shape (..., 6, 6).
    """
    t = np.asarray(t, dtype=np.float64)
    r = t[..., :3, :3]
    p = t[..., :3, 3]
    out = np.zeros((*t.shape[:-2], 6, 6), dtype=np.float64)
    out[..., :3, :3] = r
    out[..., 3:, 3:] = r
    out[..., 3:, :3] = hat(p) @ r
    return out


def se3_inverse(t: Float64[np.ndarray, "... 4 4"]) -> Float64[np.ndarray, "... 4 4"]:
    """Inverse transform: T_BA from T_AB, shape (..., 4, 4)."""
    t = np.asarray(t, dtype=np.float64)
    r_t = np.swapaxes(t[..., :3, :3], -1, -2)
    out = np.zeros_like(t)
    out[..., :3, :3] = r_t
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", r_t, t[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def se3_from_rt(
    r: Float64[np.ndarray, "... 3 3"], p: Float64[np.ndarray, "... 3"]
) -> Float64[np.ndarray, "... 4 4"]:
    """Assemble T = [[R, p], [0, 1]] (eq:transform); p in metres."""
    r = np.asarray(r, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros((*r.shape[:-2], 4, 4), dtype=np.float64)
    out[..., :3, :3] = r
    out[..., :3, 3] = p
    out[..., 3, 3] = 1.0
    return out


def so3_cumulative_product(r: Float64[np.ndarray, "N 3 3"]) -> Float64[np.ndarray, "N 3 3"]:
    """Prefix products P_i = R_0 R_1 ... R_i, computed by a log-depth parallel scan.

    Used to integrate gyro increments without a per-sample Python loop
    (eq:body-rot). Matrix multiplication is associative, so the Hillis-Steele
    scan gives the same products in O(log N) vectorised steps.

    Args:
        r: rotation increments, shape (N, 3, 3).

    Returns:
        Prefix products, shape (N, 3, 3).
    """
    p = np.array(r, dtype=np.float64, copy=True)
    n = p.shape[0]
    shift = 1
    while shift < n:
        p[shift:] = p[:-shift] @ p[shift:]
        shift *= 2
    return p


def rotation_between(
    a: Float64[np.ndarray, "3"], b: Float64[np.ndarray, "3"]
) -> Float64[np.ndarray, "3 3"]:
    """Smallest rotation R with R a/|a| = b/|b| (sec:static-start).

    Args:
        a: source direction, shape (3,), any non-zero length.
        b: target direction, shape (3,), any non-zero length.

    Returns:
        Rotation matrix, shape (3, 3). For antiparallel inputs, a rotation by pi
        about an axis perpendicular to a.
    """
    ua = np.asarray(a, dtype=np.float64) / np.linalg.norm(a)
    ub = np.asarray(b, dtype=np.float64) / np.linalg.norm(b)
    axis = np.cross(ua, ub)
    s = float(np.linalg.norm(axis))
    c = float(np.dot(ua, ub))
    if s < 1e-12:
        if c > 0.0:
            return np.eye(3)
        perp = np.cross(ua, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(ua, np.array([0.0, 1.0, 0.0]))
        return so3_exp(np.pi * perp / np.linalg.norm(perp))
    return so3_exp(axis / s * np.arctan2(s, c))
