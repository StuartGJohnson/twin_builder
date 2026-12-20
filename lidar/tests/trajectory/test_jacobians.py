"""Analytic Jacobians of Chapter 4 against central finite differences.

Implementation box "trajectory": all Jacobians match finite differences. Knot
rotation steps cover angles near 0 and near pi (lidar/CLAUDE.md, Testing).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from jaxtyping import Float64

from twinlidar.conventions import GRAVITY, se3_exp, se3_from_rt, se3_log, so3_exp, so3_log
from twinlidar.trajectory import (
    BiasKnots,
    Spline,
    accel_residual,
    evaluate,
    evaluate_with_jacobians,
    gyro_residual,
    imu_residuals,
    knot_smoothness_residual,
    knots_from_poses,
    plane_residual,
    pose_residual,
    world_point,
)

DT_NS = 50_000_000
T0_NS = 1_797_000_000_000_000_000
H = 1e-6  # perturbation (rad, m)

# Relative rotation between consecutive knots: exactly zero, tiny, series/closed
# switch, generic, large, near pi.
STEPS: list[float] = [0.0, 1e-9, 1e-4, 9.99e-3, 0.3, 1.5, 3.0, np.pi - 1e-3]


def _spline(step: float, seed: int = 0, n: int = 8) -> Spline:
    rng = np.random.default_rng(seed)
    r = [so3_exp(rng.normal(size=3))]
    for _ in range(n - 1):
        axis = rng.normal(size=3)
        r.append(r[-1] @ so3_exp(axis / np.linalg.norm(axis) * step))
    # Knot positions ~5 cm apart: accelerations of a few m/s^2, as in handheld use.
    p = np.cumsum(rng.normal(scale=0.05, size=(n, 3)), axis=0)
    return knots_from_poses(T0_NS, DT_NS, np.array(r), p)


def _perturbed(sp: Spline, m: int, xi: Float64[np.ndarray, "6"]) -> Spline:
    r, p = sp.r.copy(), sp.p.copy()
    t = se3_from_rt(r[m], p[m]) @ se3_exp(xi)
    r[m], p[m] = t[:3, :3], t[:3, 3]
    return Spline(sp.t0_ns, sp.dt_ns, r, p)


def _fd(f: Callable[[np.ndarray], np.ndarray], dim: int) -> np.ndarray:
    """Central differences of f (returning a tangent-space difference) over dim inputs."""
    cols: list[np.ndarray] = []
    for c in range(dim):
        d = np.zeros(dim)
        d[c] = H
        cols.append((f(d) - f(-d)) / (2 * H))
    return np.stack(cols, axis=-1)


def _times(sp: Spline) -> np.ndarray:
    # Inside segment 3 (knots 2..5), one near its start and one near its end.
    base = sp.t0_ns + 3 * sp.dt_ns
    return np.array([base + 12_345_678, base + 1, base + sp.dt_ns - 1], dtype=np.int64)


@pytest.mark.parametrize("step", STEPS)
def test_spline_state_jacobians(step: float) -> None:
    sp = _spline(step)
    t = _times(sp)
    st, jac = evaluate_with_jacobians(sp, t)
    assert np.all(jac.knots == np.arange(2, 6))
    for i in range(4):
        m = int(jac.knots[0, i])

        def state(d: np.ndarray, m: int = m) -> np.ndarray:
            s = evaluate(_perturbed(sp, m, d), t)
            rot = so3_log(np.swapaxes(st.r, -1, -2) @ s.r)
            return np.concatenate([rot, s.p, s.omega_b, s.v, s.a], axis=-1)

        num = _fd(state, 6)  # (M, 15, 6)
        ana = np.concatenate([jac.rot[:, i], jac.p[:, i], jac.omega_b[:, i], jac.v[:, i]], 1)
        ana = np.concatenate([ana, jac.a[:, i]], axis=1)
        scale = 1.0 + np.abs(num).max()
        np.testing.assert_allclose(ana, num, atol=1e-7 * scale)


@pytest.mark.parametrize("step", STEPS)
def test_world_point_jacobians(step: float) -> None:
    sp = _spline(step, seed=1)
    rng = np.random.default_rng(2)
    t = _times(sp)
    x_l = rng.normal(scale=5.0, size=(t.shape[0], 3))
    t_bl = se3_exp(np.r_[rng.normal(scale=0.3, size=3), rng.normal(scale=0.05, size=3)])
    delta = 0.0021
    wp = world_point(sp, t, x_l, t_bl, delta)
    # Value: eq:point-world-spline evaluated directly.
    st = evaluate(sp, t, delta)
    q = x_l @ t_bl[:3, :3].T + t_bl[:3, 3]
    np.testing.assert_allclose(wp.x, np.einsum("nij,nj->ni", st.r, q) + st.p, atol=1e-12)
    # The offset moves the last time into the next segment, so knots differ per row.
    assert wp.knots[-1, 0] == wp.knots[0, 0] + 1
    for n in range(t.shape[0]):
        for i in range(4):
            m = int(wp.knots[n, i])
            num = _fd(lambda d, m=m: world_point(_perturbed(sp, m, d), t, x_l, t_bl, delta).x, 6)
            tol = 1e-7 * (1 + np.abs(num[n]).max())
            np.testing.assert_allclose(wp.d_knots[n, i], num[n], atol=tol)
    num = _fd(lambda d: world_point(sp, t, x_l, t_bl @ se3_exp(d), delta).x, 6)
    np.testing.assert_allclose(wp.d_extrinsic, num, atol=1e-7 * (1 + np.abs(num).max()))
    num = _fd(lambda d: world_point(sp, t, x_l, t_bl, delta + d[0]).x, 1)
    np.testing.assert_allclose(wp.d_offset, num, atol=1e-7 * (1 + np.abs(num).max()))


def _bias(seed: int) -> BiasKnots:
    rng = np.random.default_rng(seed)
    return BiasKnots(
        t0_ns=T0_NS + 7_000_000,
        dt_ns=110_000_000,
        gyro=rng.normal(scale=0.01, size=(4, 3)),
        acc=rng.normal(scale=0.1, size=(4, 3)),
    )


def _perturbed_bias(b: BiasKnots, l_idx: int, d: np.ndarray) -> BiasKnots:
    g, a = b.gyro.copy(), b.acc.copy()
    a[l_idx] += d[:3]  # ConstantBias tangent [acc; gyro]
    g[l_idx] += d[3:]
    return BiasKnots(b.t0_ns, b.dt_ns, g, a)


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("kind", ["gyro", "accel"])
def test_imu_residual_jacobians(step: float, kind: str) -> None:
    sp = _spline(step, seed=3)
    bias = _bias(4)
    t = _times(sp)
    rng = np.random.default_rng(5)
    z = rng.normal(size=(t.shape[0], 3))

    def res(s: Spline, b: BiasKnots) -> np.ndarray:
        if kind == "gyro":
            return gyro_residual(s, b, t, z).r
        return accel_residual(s, b, t, z, GRAVITY).r

    out = (
        gyro_residual(sp, bias, t, z) if kind == "gyro" else accel_residual(sp, bias, t, z, GRAVITY)
    )
    for i in range(4):
        m = int(out.knots[0, i])
        num = _fd(lambda d, m=m: res(_perturbed(sp, m, d), bias), 6)
        np.testing.assert_allclose(out.d_knots[:, i], num, atol=1e-7 * (1 + np.abs(num).max()))
    for j in range(2):
        for n in range(t.shape[0]):
            l_idx = int(out.bias_knots[n, j])
            num = _fd(lambda d, l_idx=l_idx: res(sp, _perturbed_bias(bias, l_idx, d)), 6)
            np.testing.assert_allclose(out.d_bias[n, j], num[n], atol=1e-8)  # linear in b


@pytest.mark.parametrize("step", STEPS)
def test_pose_residual_jacobians(step: float) -> None:
    sp = _spline(step, seed=6)
    t = _times(sp)
    rng = np.random.default_rng(7)
    st = evaluate(sp, t)
    # Observed poses near (and one far from) the spline pose.
    scales = np.array([0.05, 0.5, 2.0])[:, None]
    noise = rng.normal(size=(t.shape[0], 6)) * scales
    t_s = se3_from_rt(st.r, st.p) @ se3_exp(noise)
    out = pose_residual(sp, t, t_s)
    np.testing.assert_allclose(out.r, se3_log(np.linalg.inv(se3_from_rt(st.r, st.p)) @ t_s))
    for i in range(4):
        m = int(out.knots[0, i])
        num = _fd(lambda d, m=m: pose_residual(_perturbed(sp, m, d), t, t_s).r, 6)
        np.testing.assert_allclose(out.d_knots[:, i], num, atol=1e-7 * (1 + np.abs(num).max()))


def test_bias_locate() -> None:
    b = _bias(0)
    t = b.t0_ns + np.array([0, 1, b.dt_ns, 3 * b.dt_ns], dtype=np.int64)
    l_idx, s = b.locate(t)
    np.testing.assert_array_equal(l_idx, [0, 0, 1, 2])
    np.testing.assert_allclose(s, [0.0, 1.0 / b.dt_ns, 0.0, 1.0])
    with pytest.raises(ValueError):
        b.locate(np.array([b.t0_ns - 1], dtype=np.int64))
    with pytest.raises(ValueError):
        b.locate(np.array([b.t0_ns + 3 * b.dt_ns + 1], dtype=np.int64))


def test_segment_with_fractional_offset() -> None:
    sp = _spline(0.3)
    t = np.array([sp.t0_ns + 2 * sp.dt_ns - 1], dtype=np.int64)
    k, u = __import__("twinlidar.trajectory", fromlist=["segment"]).segment(sp, t, 1.5e-9)
    assert int(k[0]) == 2
    np.testing.assert_allclose(u, 0.5 / sp.dt_ns, atol=1e-12)


@pytest.mark.parametrize("step", STEPS)
def test_knot_smoothness_jacobians(step: float) -> None:
    """eq:knot-smooth: both relative rotations of the triple at the given angle."""
    sp = _spline(step, seed=8, n=5)
    k = np.array([1, 2, 3])
    idx = k[:, None] + np.arange(-1, 2)
    out = knot_smoothness_residual(sp.r[idx], sp.p[idx])
    phi_a = so3_log(np.swapaxes(sp.r[idx[:, 0]], 1, 2) @ sp.r[idx[:, 1]])
    phi_b = so3_log(np.swapaxes(sp.r[idx[:, 1]], 1, 2) @ sp.r[idx[:, 2]])
    np.testing.assert_allclose(out.r[:, :3], phi_a - phi_b, atol=1e-15)
    for i in range(3):
        for row in range(k.shape[0]):
            m = int(idx[row, i])

            def res(d: np.ndarray, m: int = m) -> np.ndarray:
                s = _perturbed(sp, m, d)
                return knot_smoothness_residual(s.r[idx], s.p[idx]).r

            num = _fd(res, 6)[row]
            np.testing.assert_allclose(
                out.d_knots[row, i], num, atol=1e-7 * (1 + np.abs(num).max())
            )


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("shuffle", [False, True])
def test_plane_residual_matches_world_point(step: float, shuffle: bool) -> None:
    """plane_residual (vector form) equals w n^T times world_point and its Jacobians,
    for sorted and unsorted times."""
    sp = _spline(step, seed=10, n=12)
    rng = np.random.default_rng(11)
    t = np.sort(rng.integers(sp.t_start_ns, sp.t_end_ns, 500)).astype(np.int64)
    if shuffle:
        t = rng.permutation(t)
    x_l = rng.normal(scale=4.0, size=(500, 3))
    t_bl = se3_exp(np.r_[rng.normal(scale=0.3, size=3), rng.normal(scale=0.05, size=3)])
    n = rng.normal(size=(500, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    c = rng.normal(size=(500, 3))
    w = rng.uniform(10.0, 100.0, 500)
    pr = plane_residual(sp, t, x_l, t_bl, n, c, w)
    wp = world_point(sp, t, x_l, t_bl, 0.0)
    e = w * np.einsum("ni,ni->n", n, wp.x - c)
    d = w[:, None, None] * np.einsum("ni,nkic->nkc", n, wp.d_knots)
    np.testing.assert_array_equal(pr.knots, wp.knots)
    np.testing.assert_allclose(pr.e, e, rtol=1e-12, atol=1e-12 * np.abs(e).max())
    np.testing.assert_allclose(pr.d_knots, d, rtol=1e-10, atol=1e-12 * np.abs(d).max())
    no_jac = plane_residual(sp, t, x_l, t_bl, n, c, w, jacobians=False)
    np.testing.assert_array_equal(no_jac.e, pr.e)


@pytest.mark.parametrize("step", STEPS)
def test_imu_residuals_match_separate_functions(step: float) -> None:
    sp = _spline(step, seed=12)
    bias = _bias(13)
    t = _times(sp)
    rng = np.random.default_rng(14)
    g, a = rng.normal(size=(t.shape[0], 3)), rng.normal(size=(t.shape[0], 3))
    both = imu_residuals(sp, bias, t, g, a, GRAVITY)
    rg = gyro_residual(sp, bias, t, g)
    ra = accel_residual(sp, bias, t, a, GRAVITY)
    np.testing.assert_allclose(both.r, np.c_[rg.r, ra.r], atol=1e-12)
    np.testing.assert_allclose(both.d_knots[:, :, :3], rg.d_knots, atol=1e-12)
    np.testing.assert_allclose(both.d_knots[:, :, 3:], ra.d_knots, atol=1e-9)
    np.testing.assert_allclose(both.d_bias[:, :, :3], rg.d_bias, atol=1e-15)
    np.testing.assert_allclose(both.d_bias[:, :, 3:], ra.d_bias, atol=1e-15)
    np.testing.assert_array_equal(both.bias_knots, rg.bias_knots)
    plain = imu_residuals(sp, bias, t, g, a, GRAVITY, jacobians=False)
    np.testing.assert_array_equal(plain.r, both.r)
    np.testing.assert_array_equal(plain.knots, both.knots)
