"""Spline evaluation (spec Chapter 4, implementation box "trajectory"); Jacobians are in
test_jacobians.py, factors and fitting in test_factors.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from twinlidar.conventions import so3_exp, so3_log
from twinlidar.synthetic import load_synthetic_config
from twinlidar.synthetic.imu import synthesise_imu
from twinlidar.trajectory import (
    Spline,
    Trajectory,
    cumulative_basis,
    evaluate,
    knots_from_poses,
    load_trajectory,
    save_trajectory,
)

DT_NS = 50_000_000
T0_NS = 1_797_000_000_000_000_000


def _random_spline(seed: int, n: int = 30, rot_step: float = 0.3) -> Spline:
    rng = np.random.default_rng(seed)
    p = np.cumsum(rng.normal(0.0, 0.05, (n, 3)), axis=0)
    r = np.empty((n, 3, 3))
    r[0] = so3_exp(rng.normal(0.0, 1.0, 3))
    for k in range(1, n):
        r[k] = r[k - 1] @ so3_exp(rng.normal(0.0, rot_step, 3))
    return knots_from_poses(T0_NS, DT_NS, r, p)


def test_basis_weights_sum_to_one() -> None:
    u = np.linspace(0.0, 1.0, 101)
    lam, dlam, ddlam = cumulative_basis(u)
    # c_j = lambda_j - lambda_{j+1} with lambda_0 = 1, lambda_4 = 0 (eq:pos-spline).
    full = np.c_[np.ones_like(u), lam, np.zeros_like(u)]
    c = full[:, :-1] - full[:, 1:]
    np.testing.assert_allclose(c.sum(axis=1), 1.0, atol=1e-15)
    assert np.all(c >= -1e-15)
    # Derivatives of the cumulative basis match finite differences of lambda.
    h = 1e-6
    lp, _, _ = cumulative_basis(u[1:-1] + h)
    lm, _, _ = cumulative_basis(u[1:-1] - h)
    np.testing.assert_allclose((lp - lm) / (2 * h), dlam[1:-1], atol=1e-8)
    _, dp, _ = cumulative_basis(u[1:-1] + h)
    _, dm, _ = cumulative_basis(u[1:-1] - h)
    np.testing.assert_allclose((dp - dm) / (2 * h), ddlam[1:-1], atol=1e-7)


def test_constant_velocity_reproduced_exactly() -> None:
    v = np.array([0.7, -0.2, 0.05])
    n = 12
    tau = (np.arange(n) * DT_NS) * 1e-9
    p = tau[:, None] * v + np.array([1.0, 2.0, 3.0])
    sp = knots_from_poses(T0_NS, DT_NS, np.broadcast_to(np.eye(3), (n, 3, 3)), p)
    t = sp.t_start_ns + np.arange(997, dtype=np.int64) * ((sp.t_end_ns - sp.t_start_ns) // 997)
    st = evaluate(sp, t)
    expect = ((t - T0_NS) * 1e-9)[:, None] * v + np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(st.p, expect, atol=1e-12)
    np.testing.assert_allclose(st.v, np.broadcast_to(v, st.v.shape), atol=1e-12)
    np.testing.assert_allclose(st.a, 0.0, atol=1e-9)
    np.testing.assert_allclose(st.omega_b, 0.0, atol=1e-15)


def test_spline_passes_near_knots_and_is_continuous() -> None:
    sp = _random_spline(3)
    # Continuity across a segment boundary (C2 for position, C1 for rotation).
    k = 10
    tb = sp.t0_ns + k * sp.dt_ns
    a = evaluate(sp, np.array([tb - 1], dtype=np.int64))
    b = evaluate(sp, np.array([tb], dtype=np.int64))
    np.testing.assert_allclose(a.p, b.p, atol=1e-7)
    np.testing.assert_allclose(a.v, b.v, atol=1e-5)
    np.testing.assert_allclose(so3_log(a.r[0].T @ b.r[0]), 0.0, atol=1e-6)
    np.testing.assert_allclose(a.omega_b, b.omega_b, atol=1e-4)


def test_omega_recursion_matches_finite_differences() -> None:
    """eq:omega-recursion against R^T dR/dt, including large knot steps (angles near pi)."""
    for seed, step in ((0, 0.3), (1, 1.6)):
        sp = _random_spline(seed, rot_step=step)
        rng = np.random.default_rng(seed + 10)
        t = rng.integers(sp.t_start_ns + 1000, sp.t_end_ns - 1000, 200).astype(np.int64)
        h_ns = 100
        st = evaluate(sp, t)
        rp = evaluate(sp, t + h_ns).r
        rm = evaluate(sp, t - h_ns).r
        fd = so3_log(np.swapaxes(rm, 1, 2) @ rp) / (2 * h_ns * 1e-9)
        np.testing.assert_allclose(st.omega_b, fd, atol=1e-5 * max(1.0, step * 20))
        # Position derivatives too.
        pp = evaluate(sp, t + 1000).p
        pm = evaluate(sp, t - 1000).p
        np.testing.assert_allclose(st.v, (pp - pm) / 2e-6, atol=1e-6)


def test_noise_free_imu_matches_spline_derivatives() -> None:
    """Noise-free synthetic IMU (Ch. 12) equals finite differences of the truth spline.

    An independent check of the generator; the Ch. 4 test "IMU residuals vanish on
    noise-free synthetic data" itself is in test_factors.py.
    """
    cfg = load_synthetic_config()
    sp = _random_spline(5, n=60, rot_step=0.2)
    imu = synthesise_imu(cfg.imu, sp, sp.t_start_ns, 2.0, np.random.default_rng(0), noise=False)
    h = 20_000  # 20 us
    # Acceleration is only C0 at knots (the jerk jumps), so a central difference
    # straddling a knot is not exact: compare away from knots.
    phase = (imu.t_ns - sp.t0_ns) % sp.dt_ns
    ok = (phase > 2 * h) & (phase < sp.dt_ns - 2 * h)
    ok[:5] = False
    ok[-5:] = False
    inner = np.flatnonzero(ok)
    t = imu.t_ns[inner]
    r0 = evaluate(sp, t).r
    rp = evaluate(sp, t + h).r
    rm = evaluate(sp, t - h).r
    omega_fd = so3_log(np.swapaxes(rm, 1, 2) @ rp) / (2 * h * 1e-9)
    gyro = imu.gyro[inner] - np.asarray(cfg.imu.gyro_bias0)
    np.testing.assert_allclose(gyro, omega_fd, atol=1e-4)
    pp, p0, pm = evaluate(sp, t + h).p, evaluate(sp, t).p, evaluate(sp, t - h).p
    a_fd = (pp - 2 * p0 + pm) / (h * 1e-9) ** 2
    g = np.array([0.0, 0.0, -cfg.imu.gravity_m_s2])
    f_fd = np.einsum("nji,nj->ni", r0, a_fd - g)
    acc = imu.acc[inner] - np.asarray(cfg.imu.acc_bias0)
    np.testing.assert_allclose(acc, f_fd, atol=1e-3)
    assert t.shape[0] > 300


def test_trajectory_file_round_trip(tmp_path: Path) -> None:
    sp = _random_spline(7)
    tr = Trajectory(
        spline=sp,
        bias_t_ns=np.array([T0_NS, T0_NS + 10**9], dtype=np.int64),
        bias_gyro=np.array([[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]]),
        bias_acc=np.zeros((2, 3)),
        t_bl=np.eye(4),
        delta_lb_ns=3_000_000,
        valid=np.ones(sp.n_knots, dtype=bool),
    )
    save_trajectory(tmp_path / "t.npz", tr)
    back = load_trajectory(tmp_path / "t.npz")
    assert back.spline.t0_ns == sp.t0_ns and back.spline.dt_ns == sp.dt_ns
    np.testing.assert_allclose(back.spline.r, sp.r, atol=1e-14)
    np.testing.assert_array_equal(back.spline.p, sp.p)
    assert back.delta_lb_ns == 3_000_000
    np.testing.assert_array_equal(back.bias_gyro, tr.bias_gyro)
