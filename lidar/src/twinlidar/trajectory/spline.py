"""Uniform cubic B-spline trajectory, evaluation only (spec Chapter 4).

The body trajectory T_WB(tau) is split into a rotation spline on SO(3)
(eq:rot-spline) and a position spline on R^3 (eq:pos-spline). This module
evaluates pose, body angular velocity (eq:omega-recursion), world velocity and
world acceleration (eq:pos-derivatives). Jacobians and factors are added with
the trajectory stage; the synthetic generator (Chapter 12) uses this module for
its ground truth.

Time convention: knot k sits at t0_ns + k * dt_ns (sec:knots). A time t lies in
segment k when t0 + k dt <= t < t0 + (k + 1) dt, and uses knots k-1 .. k+2, so the
spline is defined on [t0 + dt, t0 + (N - 2) dt).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar.conventions import (
    hat,
    so3_exp,
    so3_log,
    so3_right_jacobian,
    so3_right_jacobian_inverse,
)


@dataclass(frozen=True)
class Spline:
    """Knots of T_WB (sec:knots).

    Attributes:
        t0_ns: time of knot 0 (ns, host clock).
        dt_ns: knot spacing (ns).
        r: knot rotations R_WB, shape (N, 3, 3).
        p: knot positions p^W_WB (m), shape (N, 3).
    """

    t0_ns: int
    dt_ns: int
    r: Float64[np.ndarray, "N 3 3"]
    p: Float64[np.ndarray, "N 3"]

    @property
    def n_knots(self) -> int:
        return int(self.p.shape[0])

    @property
    def t_start_ns(self) -> int:
        """First time the spline is defined (knot 1)."""
        return self.t0_ns + self.dt_ns

    @property
    def t_end_ns(self) -> int:
        """End of the defined interval (knot N-2, exclusive)."""
        return self.t0_ns + (self.n_knots - 2) * self.dt_ns


@dataclass(frozen=True)
class SplineState:
    """Spline evaluated at M times.

    Attributes:
        r: R_WB, shape (M, 3, 3).
        p: position of B in W (m), shape (M, 3).
        omega_b: body angular velocity in B (rad/s), shape (M, 3).
        v: world velocity of B's origin (m/s), shape (M, 3).
        a: world acceleration of B's origin (m/s^2), shape (M, 3).
    """

    r: Float64[np.ndarray, "M 3 3"]
    p: Float64[np.ndarray, "M 3"]
    omega_b: Float64[np.ndarray, "M 3"]
    v: Float64[np.ndarray, "M 3"]
    a: Float64[np.ndarray, "M 3"]


def cumulative_basis(
    u: Float64[np.ndarray, " M"],
) -> tuple[Float64[np.ndarray, "M 3"], Float64[np.ndarray, "M 3"], Float64[np.ndarray, "M 3"]]:
    """lambda_j(u), lambda_j'(u), lambda_j''(u) for j = 1, 2, 3 (eq:basis, eq:basis-derivatives).

    Derivatives are with respect to u; divide by dt (dt^2) for time derivatives.
    """
    u = np.asarray(u, dtype=np.float64)
    lam = np.stack(
        [
            (5.0 + 3.0 * u - 3.0 * u**2 + u**3) / 6.0,
            (1.0 + 3.0 * u + 3.0 * u**2 - 2.0 * u**3) / 6.0,
            u**3 / 6.0,
        ],
        axis=-1,
    )
    dlam = np.stack([0.5 * (1.0 - u) ** 2, 0.5 * (1.0 + 2.0 * u - 2.0 * u**2), 0.5 * u**2], axis=-1)
    ddlam = np.stack([u - 1.0, 1.0 - 2.0 * u, u], axis=-1)
    return lam, dlam, ddlam


def segment(
    spline: Spline, t_ns: Int64[np.ndarray, " M"], offset_s: float = 0.0
) -> tuple[Int64[np.ndarray, " M"], Float64[np.ndarray, " M"]]:
    """Segment index k and normalised time u in [0, 1) of each time (sec:knots).

    Args:
        spline: the spline.
        t_ns: absolute times (ns), shape (M,).
        offset_s: a common time shift (s) added to every time, e.g. the clock offset
            delta_LB of eq:clock-offset; may be fractional nanoseconds.

    Raises:
        ValueError: a time outside the defined interval [t_start_ns, t_end_ns).
    """
    t = np.asarray(t_ns, dtype=np.int64)
    rel = t - spline.t0_ns  # int64: exact
    k = rel // spline.dt_ns
    frac = (rel - k * spline.dt_ns).astype(np.float64) + offset_s * 1e9  # ns in segment
    shift = np.floor(frac / spline.dt_ns).astype(np.int64)
    k = k + shift
    frac = frac - shift * float(spline.dt_ns)
    if t.size and (int(k.min()) < 1 or int(k.max()) > spline.n_knots - 3):
        raise ValueError(
            f"times outside the spline interval [{spline.t_start_ns}, {spline.t_end_ns}) ns"
        )
    u = np.clip(frac / float(spline.dt_ns), 0.0, np.nextafter(1.0, 0.0))
    return k.astype(np.int64), u


@dataclass(frozen=True)
class SplineJacobians:
    """Jacobians of a :class:`SplineState` with respect to the four knots of each time.

    Knot i (i = 0..3) of time m is ``knots[m, i]`` = k-1+i. Each block is with
    respect to that knot's right perturbation [delta; rho] (rotation first, as
    GTSAM's Pose3 tangent), shape (M, 4, 3, 6).

    Attributes:
        knots: knot indices, shape (M, 4).
        rot: d epsilon / d xi, where R(tau) <- R(tau) Exp(epsilon) (eq:rot-spline-jacobian).
        p: d p / d xi.
        omega_b: d omega_B / d xi (from eq:omega-recursion).
        v: d v / d xi.
        a: d a / d xi.
    """

    knots: Int64[np.ndarray, "M 4"]
    rot: Float64[np.ndarray, "M 4 3 6"]
    p: Float64[np.ndarray, "M 4 3 6"]
    omega_b: Float64[np.ndarray, "M 4 3 6"]
    v: Float64[np.ndarray, "M 4 3 6"]
    a: Float64[np.ndarray, "M 4 3 6"]


@dataclass(frozen=True)
class PoseJacobians:
    """The rotation and position blocks of :class:`SplineJacobians` (same conventions)."""

    knots: Int64[np.ndarray, "M 4"]
    rot: Float64[np.ndarray, "M 4 3 6"]
    p: Float64[np.ndarray, "M 4 3 6"]


def _evaluate(
    spline: Spline, t_ns: Int64[np.ndarray, " M"], offset_s: float, jacobians: str
) -> tuple[SplineState, SplineJacobians | None, PoseJacobians | None]:
    """Shared evaluation; ``jacobians`` is "none", "pose" (R and p only) or "all"."""
    k, u = segment(spline, t_ns, offset_s)
    m = k.shape[0]
    dt = spline.dt_ns * 1e-9
    lam, dlam, ddlam = cumulative_basis(u)
    dlam = dlam / dt
    ddlam = ddlam / (dt * dt)

    idx = k[:, None] + np.arange(-1, 3)[None, :]  # knots k-1 .. k+2, shape (M, 4)
    pk = spline.p[idx]  # (M, 4, 3)
    d = pk[:, 1:] - pk[:, :-1]  # d_j, j = 1..3
    p = pk[:, 0] + np.einsum("mj,mjc->mc", lam, d)  # eq:pos-spline
    v = np.einsum("mj,mjc->mc", dlam, d)  # eq:pos-derivatives
    a = np.einsum("mj,mjc->mc", ddlam, d)

    # Knot differences depend only on the segment: compute them once per segment.
    uk, inv = np.unique(k, return_inverse=True)
    inv = inv.ravel()
    ridx = uk[:, None] + np.arange(-1, 3)[None, :]
    rk_u = spline.r[ridx]  # (U, 4, 3, 3)
    rel_u = np.swapaxes(rk_u[:, :-1], -1, -2) @ rk_u[:, 1:]  # Exp(phi_j) = R_{k-2+j}^T R_{k-1+j}
    phi_u = so3_log(rel_u)  # (U, 3, 3): phi_j in row j-1
    phi = phi_u[inv]
    r = rk_u[inv, 0]
    omega = np.zeros_like(p)
    a_mats: list[np.ndarray] = []
    omega_prev: list[np.ndarray] = []  # omega^(j-1), j = 1..3
    for j in range(3):  # eq:rot-spline and eq:omega-recursion (three terms, not per point)
        aj = so3_exp(lam[:, j, None] * phi[:, j])
        a_mats.append(aj)
        omega_prev.append(omega)
        r = r @ aj
        omega = np.einsum("mji,mj->mi", aj, omega) + dlam[:, j, None] * phi[:, j]
    state = SplineState(r=r, p=p, omega_b=omega, v=v, a=a)
    if jacobians == "none":
        return state, None, None
    full = jacobians == "all"
    rk = rk_u[inv]  # (M, 4, 3, 3)

    # Position, velocity, acceleration: knot weights c_i = lambda_i - lambda_{i+1}
    # (lambda_0 = 1, lambda_4 = 0); a knot's rho moves its position by R_m rho.
    one, zero = np.ones((m, 1)), np.zeros((m, 1))
    lam_f = np.concatenate([one, lam, zero], axis=1)
    c = lam_f[:, :-1] - lam_f[:, 1:]
    jp = np.zeros((m, 4, 3, 6))
    jp[..., 3:] = c[:, :, None, None] * rk

    # Rotation (eq:rot-spline-jacobian) and angular velocity.
    # P_j = A_{j+1} ... A_3, so P_3 = I and P_0 = A_1 A_2 A_3.
    eye = np.broadcast_to(np.eye(3), (m, 3, 3))
    p_mats = [eye] * 4
    for j in (2, 1, 0):
        p_mats[j] = a_mats[j] @ p_mats[j + 1]
    jr = np.zeros((m, 4, 3, 6))
    jw = np.zeros((m, 4, 3, 6)) if full else jr[:0]
    jr[:, 0, :, :3] = np.swapaxes(p_mats[0], -1, -2)
    # dphi_j = J_r^-1(phi_j) (delta_b - Exp(phi_j)^T delta_a), a = j-1, b = j: per segment.
    jinv_u = so3_right_jacobian_inverse(phi_u)  # (U, 3, 3, 3)
    da_u = -jinv_u @ np.swapaxes(rel_u, -1, -2)
    for j in range(1, 4):  # difference j joins knots j-1 and j (local indices)
        ph = phi[:, j - 1]
        d_b = jinv_u[inv, j - 1]
        d_a = da_u[inv, j - 1]
        # eta_j = lambda_j J_r(lambda_j phi_j) dphi_j
        n_j = lam[:, j - 1, None, None] * so3_right_jacobian(lam[:, j - 1, None] * ph)
        pt = np.swapaxes(p_mats[j], -1, -2)
        g_rot = pt @ n_j  # d epsilon / d phi_j
        jr[:, j, :, :3] += g_rot @ d_b
        jr[:, j - 1, :, :3] += g_rot @ d_a
        if full:
            aw = np.einsum("mji,mj->mi", a_mats[j - 1], omega_prev[j - 1])  # A_j^T omega^(j-1)
            g_om = pt @ (hat(aw) @ n_j + dlam[:, j - 1, None, None] * eye)  # d omega / d phi_j
            jw[:, j, :, :3] += g_om @ d_b
            jw[:, j - 1, :, :3] += g_om @ d_a
    if not full:
        return state, None, PoseJacobians(knots=idx, rot=jr, p=jp)
    dlam_f = np.concatenate([zero, dlam, zero], axis=1)
    ddlam_f = np.concatenate([zero, ddlam, zero], axis=1)
    dc = dlam_f[:, :-1] - dlam_f[:, 1:]
    ddc = ddlam_f[:, :-1] - ddlam_f[:, 1:]
    jv = np.zeros((m, 4, 3, 6))
    ja = np.zeros((m, 4, 3, 6))
    jv[..., 3:] = dc[:, :, None, None] * rk
    ja[..., 3:] = ddc[:, :, None, None] * rk
    return state, SplineJacobians(knots=idx, rot=jr, p=jp, omega_b=jw, v=jv, a=ja), None


def evaluate(spline: Spline, t_ns: Int64[np.ndarray, " M"], offset_s: float = 0.0) -> SplineState:
    """Evaluate the spline at absolute times (ns, host clock) plus ``offset_s`` (s).

    Implements eq:pos-spline, eq:pos-derivatives, eq:rot-spline and
    eq:omega-recursion. Vectorised over the M times.
    """
    return _evaluate(spline, t_ns, offset_s, "none")[0]


def evaluate_with_jacobians(
    spline: Spline, t_ns: Int64[np.ndarray, " M"], offset_s: float = 0.0
) -> tuple[SplineState, SplineJacobians]:
    """:func:`evaluate` plus the Jacobians with respect to the four knots of each time.

    Rotation Jacobians follow eq:rot-spline-jacobian; the angular-velocity Jacobian
    differentiates eq:omega-recursion: with A_j perturbed on the right by eta_j,
    d omega^(j) = A_j^T d omega^(j-1) + [A_j^T omega^(j-1)]x eta_j + lambda_j' dphi_j.
    """
    state, jac, _ = _evaluate(spline, t_ns, offset_s, "all")
    assert jac is not None
    return state, jac


def evaluate_with_pose_jacobians(
    spline: Spline, t_ns: Int64[np.ndarray, " M"], offset_s: float = 0.0
) -> tuple[SplineState, PoseJacobians]:
    """:func:`evaluate` plus the Jacobians of R and p only (cheaper; for point residuals)."""
    state, _, jac = _evaluate(spline, t_ns, offset_s, "pose")
    assert jac is not None
    return state, jac


def knots_from_poses(
    t0_ns: int,
    dt_ns: int,
    r: Float64[np.ndarray, "N 3 3"],
    p: Float64[np.ndarray, "N 3"],
) -> Spline:
    """A spline whose knots are the given poses (no fitting).

    Used by the synthetic generator: the truth is defined as this spline, so its
    derivatives are exact (sec:synthetic, Trajectories).
    """
    if r.shape[0] != p.shape[0] or r.shape[0] < 4:
        raise ValueError("need at least 4 knots with matching rotations and positions")
    return Spline(
        t0_ns=int(t0_ns),
        dt_ns=int(dt_ns),
        r=np.asarray(r, dtype=np.float64),
        p=np.asarray(p, dtype=np.float64),
    )
