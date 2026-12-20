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

from twinlidar.conventions import so3_exp, so3_log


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


def segment(spline: Spline, t_ns: Int64[np.ndarray, " M"]) -> tuple[np.ndarray, np.ndarray]:
    """Segment index k and normalised time u in [0, 1) of each time (sec:knots).

    Raises:
        ValueError: a time outside the defined interval [t_start_ns, t_end_ns).
    """
    t = np.asarray(t_ns, dtype=np.int64)
    rel = t - spline.t0_ns  # int64: exact
    k = rel // spline.dt_ns
    if t.size and (int(k.min()) < 1 or int(k.max()) > spline.n_knots - 3):
        raise ValueError(
            f"times outside the spline interval [{spline.t_start_ns}, {spline.t_end_ns}) ns"
        )
    u = (rel - k * spline.dt_ns).astype(np.float64) / float(spline.dt_ns)
    return k.astype(np.int64), u


def evaluate(spline: Spline, t_ns: Int64[np.ndarray, " M"]) -> SplineState:
    """Evaluate the spline at absolute times (ns, host clock).

    Implements eq:pos-spline, eq:pos-derivatives, eq:rot-spline and
    eq:omega-recursion. Vectorised over the M times.
    """
    k, u = segment(spline, t_ns)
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

    rk = spline.r[idx]  # (M, 4, 3, 3)
    phi = so3_log(np.swapaxes(rk[:, :-1], -1, -2) @ rk[:, 1:])  # (M, 3, 3): phi_j
    r = rk[:, 0]
    omega = np.zeros_like(p)
    for j in range(3):  # eq:rot-spline and eq:omega-recursion (three terms, not per point)
        aj = so3_exp(lam[:, j, None] * phi[:, j])
        r = r @ aj
        omega = np.einsum("mji,mj->mi", aj, omega) + dlam[:, j, None] * phi[:, j]
    return SplineState(r=r, p=p, omega_b=omega, v=v, a=a)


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
