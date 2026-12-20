"""Residuals on the spline and their analytic Jacobians (spec Chapter 4).

* :func:`world_point`: eq:point-world-spline with the Jacobians of sec:point-jacobians.
* :func:`gyro_residual`, :func:`accel_residual`: eq:gyro-residual, eq:acc-residual.
* :func:`pose_residual`: the pose term of sec:spline-fit, Log(T_WB(tau)^-1 T_s).
* :func:`knot_smoothness_residual`: second differences of knots, eq:knot-smooth.

All functions are vectorised over samples. Jacobians are with respect to right
perturbations (eq:right-perturbation), tangent ordered rotation first, matching
GTSAM: Pose3 knots and the extrinsic E take [delta; rho]; bias knots take
GTSAM's ``imuBias::ConstantBias`` tangent [acc (3); gyro (3)].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar.conventions import (
    hat,
    se3_adjoint,
    se3_from_rt,
    se3_inverse,
    se3_log,
    se3_right_jacobian_inverse,
    so3_log,
    so3_right_jacobian_inverse,
)
from twinlidar.trajectory.spline import Spline, evaluate_with_jacobians


@dataclass(frozen=True)
class BiasKnots:
    """Piecewise-linear IMU biases (sec:imu-residuals, Biases).

    Attributes:
        t0_ns: time of bias knot 0 (ns).
        dt_ns: bias knot spacing (ns).
        gyro: gyro bias knots (rad/s, frame B), shape (L, 3).
        acc: accelerometer bias knots (m/s^2, frame B), shape (L, 3).
    """

    t0_ns: int
    dt_ns: int
    gyro: Float64[np.ndarray, "L 3"]
    acc: Float64[np.ndarray, "L 3"]

    @property
    def n_knots(self) -> int:
        return int(self.gyro.shape[0])

    def times_ns(self) -> Int64[np.ndarray, " L"]:
        return self.t0_ns + np.arange(self.n_knots, dtype=np.int64) * self.dt_ns

    def locate(
        self, t_ns: Int64[np.ndarray, " M"]
    ) -> tuple[Int64[np.ndarray, " M"], Float64[np.ndarray, " M"]]:
        """Bias interval l and fraction s in [0, 1] (b = (1-s) b_l + s b_{l+1}).

        Raises:
            ValueError: a time outside [t0, t0 + (L-1) dt].
        """
        rel = np.asarray(t_ns, dtype=np.int64) - self.t0_ns
        l_idx = np.minimum(rel // self.dt_ns, self.n_knots - 2)
        if rel.size and (int(rel.min()) < 0 or int(l_idx.min()) < 0):
            raise ValueError("times before the first bias knot")
        s = (rel - l_idx * self.dt_ns).astype(np.float64) / float(self.dt_ns)
        if rel.size and float(s.max()) > 1.0:
            raise ValueError("times after the last bias knot")
        return l_idx.astype(np.int64), s


@dataclass(frozen=True)
class ImuResidual:
    """IMU residuals of M samples and their Jacobians.

    Attributes:
        r: residuals, shape (M, 3).
        knots: pose knot indices, shape (M, 4).
        d_knots: d r / d xi of each pose knot, shape (M, 4, 3, 6).
        bias_knots: bias knot indices l, l+1, shape (M, 2).
        d_bias: d r / d bias tangent [acc; gyro] of each bias knot, shape (M, 2, 3, 6).
    """

    r: Float64[np.ndarray, "M 3"]
    knots: Int64[np.ndarray, "M 4"]
    d_knots: Float64[np.ndarray, "M 4 3 6"]
    bias_knots: Int64[np.ndarray, "M 2"]
    d_bias: Float64[np.ndarray, "M 2 3 6"]


def _bias_part(
    bias: BiasKnots, t_ns: Int64[np.ndarray, " M"], gyro: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolated bias (M, 3), knot indices (M, 2) and Jacobian blocks (M, 2, 3, 6)."""
    l_idx, s = bias.locate(t_ns)
    knots = bias.gyro if gyro else bias.acc
    b = (1.0 - s)[:, None] * knots[l_idx] + s[:, None] * knots[l_idx + 1]
    jb = np.zeros((s.shape[0], 2, 3, 6))
    cols = slice(3, 6) if gyro else slice(0, 3)
    eye = np.eye(3)
    jb[:, 0, :, cols] = (1.0 - s)[:, None, None] * eye
    jb[:, 1, :, cols] = s[:, None, None] * eye
    return b, np.c_[l_idx, l_idx + 1], jb


def gyro_residual(
    spline: Spline,
    bias: BiasKnots,
    t_ns: Int64[np.ndarray, " M"],
    gyro: Float64[np.ndarray, "M 3"],
) -> ImuResidual:
    """eq:gyro-residual: r_g = omega_B(tau) + b_g(tau) - gyro (rad/s), with Jacobians.

    Args:
        spline: pose knots of T_WB.
        bias: bias knots.
        t_ns: IMU sample times (ns, IMU clock = spline time), shape (M,).
        gyro: measured angular velocity (rad/s, frame B), shape (M, 3).
    """
    st, jac = evaluate_with_jacobians(spline, t_ns)
    b, bk, jb = _bias_part(bias, t_ns, gyro=True)
    return ImuResidual(st.omega_b + b - gyro, jac.knots, jac.omega_b, bk, jb)


def accel_residual(
    spline: Spline,
    bias: BiasKnots,
    t_ns: Int64[np.ndarray, " M"],
    acc: Float64[np.ndarray, "M 3"],
    gravity_m_s2: float,
) -> ImuResidual:
    """eq:acc-residual: r_a = R^T (a - g_W) + b_a(tau) - acc (m/s^2), with Jacobians.

    g_W = (0, 0, -g) (sec:gravity). With R <- R Exp(eps), d(R^T w) = [R^T w]x eps.

    Args:
        spline: pose knots of T_WB.
        bias: bias knots.
        t_ns: IMU sample times (ns), shape (M,).
        acc: measured specific force (m/s^2, frame B), shape (M, 3).
        gravity_m_s2: g.
    """
    st, jac = evaluate_with_jacobians(spline, t_ns)
    w = st.a - np.array([0.0, 0.0, -gravity_m_s2])
    rt = np.swapaxes(st.r, -1, -2)
    f = np.einsum("mij,mj->mi", rt, w)
    b, bk, jb = _bias_part(bias, t_ns, gyro=False)
    d = np.einsum("mab,mkbc->mkac", hat(f), jac.rot) + np.einsum("mab,mkbc->mkac", rt, jac.a)
    return ImuResidual(f + b - acc, jac.knots, d, bk, jb)


@dataclass(frozen=True)
class WorldPoint:
    """World points of N returns and their Jacobians (sec:point-jacobians).

    Attributes:
        x: points in W (m), shape (N, 3).
        knots: pose knot indices, shape (N, 4).
        d_knots: d x / d xi of each knot, shape (N, 4, 3, 6).
        d_extrinsic: d x / d [phi_E; rho_E] of T_BL, shape (N, 3, 6).
        d_offset: d x / d delta_LB (m/s), shape (N, 3, 1).
    """

    x: Float64[np.ndarray, "N 3"]
    knots: Int64[np.ndarray, "N 4"]
    d_knots: Float64[np.ndarray, "N 4 3 6"]
    d_extrinsic: Float64[np.ndarray, "N 3 6"]
    d_offset: Float64[np.ndarray, "N 3 1"]


def world_point(
    spline: Spline,
    t_ns: Int64[np.ndarray, " N"],
    x_l: Float64[np.ndarray, "N 3"],
    t_bl: Float64[np.ndarray, "4 4"],
    delta_lb_s: float,
) -> WorldPoint:
    """eq:point-world-spline: x_W = R(tau) (R_BL x_L + p_BL) + p(tau), tau = t + delta_LB.

    Args:
        spline: pose knots of T_WB.
        t_ns: return times on the lidar clock (ns), shape (N,).
        x_l: returns in L (m), shape (N, 3).
        t_bl: extrinsic T_BL (L -> B).
        delta_lb_s: clock offset delta_LB (s), eq:clock-offset.
    """
    st, jac = evaluate_with_jacobians(spline, t_ns, delta_lb_s)
    r_bl, p_bl = t_bl[:3, :3], t_bl[:3, 3]
    xl = np.asarray(x_l, dtype=np.float64)
    q = xl @ r_bl.T + p_bl
    x = np.einsum("nij,nj->ni", st.r, q) + st.p
    # d x / d eps = -R [q]x, then through the knots.
    dx_deps = -st.r @ hat(q)
    d_knots = np.einsum("nab,nkbc->nkac", dx_deps, jac.rot) + jac.p
    d_ext = np.concatenate([-st.r @ (r_bl @ hat(xl)), st.r @ r_bl], axis=-1)
    d_off = np.einsum("nij,nj->ni", st.r, np.cross(st.omega_b, q)) + st.v
    return WorldPoint(x, jac.knots, d_knots, d_ext, d_off[:, :, None])


@dataclass(frozen=True)
class PoseResidual:
    """Pose residuals e = Log(T_WB(tau)^-1 T_s) of M samples (sec:spline-fit).

    Attributes:
        r: residuals [phi; rho], shape (M, 6).
        knots: pose knot indices, shape (M, 4).
        d_knots: d e / d xi of each knot, shape (M, 4, 6, 6).
    """

    r: Float64[np.ndarray, "M 6"]
    knots: Int64[np.ndarray, "M 4"]
    d_knots: Float64[np.ndarray, "M 4 6 6"]


def pose_residual(
    spline: Spline, t_ns: Int64[np.ndarray, " M"], t_s: Float64[np.ndarray, "M 4 4"]
) -> PoseResidual:
    """Residual of observed poses T_s of B in W at times t_ns (sec:spline-fit).

    With T(tau) perturbed on the right by xi_T = [eps; R^T dp] and E = T^-1 T_s,
    e = Log(E) changes by -J_r^-1(e) Ad_{E^-1} xi_T.
    """
    st, jac = evaluate_with_jacobians(spline, t_ns)
    t_tau = se3_from_rt(st.r, st.p)
    e_mat = se3_inverse(t_tau) @ np.asarray(t_s, dtype=np.float64)
    e = se3_log(e_mat)
    d_e = -se3_right_jacobian_inverse(e) @ se3_adjoint(se3_inverse(e_mat))  # (M, 6, 6)
    rt = np.swapaxes(st.r, -1, -2)
    xi_t = np.concatenate([jac.rot, np.einsum("mab,mkbc->mkac", rt, jac.p)], axis=2)
    return PoseResidual(e, jac.knots, np.einsum("mab,mkbc->mkac", d_e, xi_t))


@dataclass(frozen=True)
class SmoothnessResidual:
    """Knot smoothness residuals of M knot triples (eq:knot-smooth).

    Attributes:
        r: residuals [rotation (rad); position (m)], shape (M, 6).
        d_knots: d r / d xi of knots k-1, k, k+1, shape (M, 3, 6, 6).
    """

    r: Float64[np.ndarray, "M 6"]
    d_knots: Float64[np.ndarray, "M 3 6 6"]


def knot_smoothness_residual(
    r: Float64[np.ndarray, "M 3 3 3"], p: Float64[np.ndarray, "M 3 3"]
) -> SmoothnessResidual:
    """eq:knot-smooth for triples of consecutive knots (k-1, k, k+1).

    r_s = [Log(R_{k-1}^T R_k) - Log(R_k^T R_{k+1}); p_{k+1} - 2 p_k + p_{k-1}].
    For phi = Log(R_a^T R_b), d phi = J_r^-1(phi) (delta_b - Exp(phi)^T delta_a)
    (sec:point-jacobians); a knot's rho moves its position by R_m rho.

    Args:
        r: knot rotations R_WB, shape (M, 3, 3, 3).
        p: knot positions (m, W), shape (M, 3, 3).
    """
    r = np.asarray(r, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    rel = np.swapaxes(r[:, :-1], -1, -2) @ r[:, 1:]  # (M, 2, 3, 3): Exp(phi_a), Exp(phi_b)
    phi = so3_log(rel)
    jinv = so3_right_jacobian_inverse(phi)
    d_a = -jinv @ np.swapaxes(rel, -1, -2)  # d phi / d delta of the first knot of the pair
    m = r.shape[0]
    d = np.zeros((m, 3, 6, 6))
    # rotation rows: phi_a (knots 0, 1) minus phi_b (knots 1, 2)
    d[:, 0, :3, :3] = d_a[:, 0]
    d[:, 1, :3, :3] = jinv[:, 0] - d_a[:, 1]
    d[:, 2, :3, :3] = -jinv[:, 1]
    # position rows: weights (1, -2, 1)
    for i, c in enumerate((1.0, -2.0, 1.0)):
        d[:, i, 3:, 3:] = c * r[:, i]
    res = np.concatenate([phi[:, 0] - phi[:, 1], p[:, 2] - 2.0 * p[:, 1] + p[:, 0]], axis=-1)
    return SmoothnessResidual(res, d)
