"""Tests of the conventions implementation box (spec Chapter 2)."""

from __future__ import annotations

import numpy as np
import pytest
from jaxtyping import Float64

from twinlidar import _libs
from twinlidar.conventions import (
    cross,
    hat,
    rotation_between,
    se3_adjoint,
    se3_exp,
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


def _random_axes(rng: np.random.Generator, n: int) -> Float64[np.ndarray, "N 3"]:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# Angles covering the regimes: tiny, series/closed-form switch, generic, near pi.
ANGLES: list[float] = [
    0.0,
    1e-12,
    1e-8,
    1e-6,
    1e-3,
    9.99e-3,
    1.001e-2,
    0.3,
    1.5,
    3.0,
    np.pi - 1e-3,
    np.pi - 1e-6,
    np.pi - 1e-9,
]


def _phis(seed: int, angle: float, n: int = 20) -> Float64[np.ndarray, "N 3"]:
    rng = np.random.default_rng(seed)
    return _random_axes(rng, n) * angle


def test_hat_vee() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(10, 3))
    b = rng.normal(size=(10, 3))
    np.testing.assert_allclose(np.einsum("nij,nj->ni", hat(a), b), np.cross(a, b), atol=1e-14)
    np.testing.assert_allclose(vee(hat(a)), a)


@pytest.mark.parametrize("angle", ANGLES)
def test_so3_exp_is_rotation(angle: float) -> None:
    r = so3_exp(_phis(1, angle))
    eye = np.broadcast_to(np.eye(3), r.shape)
    np.testing.assert_allclose(r @ np.swapaxes(r, 1, 2), eye, atol=1e-13)
    np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-13)


@pytest.mark.parametrize("angle", ANGLES)
def test_so3_log_exp_roundtrip(angle: float) -> None:
    phi = _phis(2, angle)
    back = so3_log(so3_exp(phi))
    if angle > np.pi - 1e-6:
        # Near pi, phi and -phi are the same rotation up to rounding; compare rotations.
        np.testing.assert_allclose(so3_exp(back), so3_exp(phi), atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(back, axis=1), angle, atol=1e-7)
    else:
        np.testing.assert_allclose(back, phi, atol=1e-12, rtol=1e-10)


def test_so3_exp_matches_matrix_exponential() -> None:
    expm = _libs.linalg().expm
    for phi in _phis(3, 1.2, 5):
        np.testing.assert_allclose(so3_exp(phi), expm(hat(phi)), atol=1e-13)


@pytest.mark.parametrize("angle", ANGLES)
def test_se3_log_exp_roundtrip(angle: float) -> None:
    rng = np.random.default_rng(4)
    xi = np.concatenate([_phis(4, angle), rng.normal(size=(20, 3))], axis=1)
    back = se3_log(se3_exp(xi))
    if angle > np.pi - 1e-6:
        np.testing.assert_allclose(se3_exp(back), se3_exp(xi), atol=1e-9)
    else:
        np.testing.assert_allclose(back, xi, atol=1e-10, rtol=1e-9)


def test_se3_exp_matches_matrix_exponential() -> None:
    expm = _libs.linalg().expm
    rng = np.random.default_rng(5)
    for _ in range(5):
        xi = rng.normal(size=6)
        m = np.zeros((4, 4))
        m[:3, :3] = hat(xi[:3])
        m[:3, 3] = xi[3:]
        np.testing.assert_allclose(se3_exp(xi), expm(m), atol=1e-12)


@pytest.mark.parametrize("angle", ANGLES)
def test_right_jacobian_finite_difference(angle: float) -> None:
    """Exp(phi + d) ~= Exp(phi) Exp(J_r(phi) d), eq:right-jacobian."""
    h = 1e-7
    for phi in _phis(6, angle, 5):
        jr = so3_right_jacobian(phi)
        r = so3_exp(phi)
        num = np.empty((3, 3))
        for i in range(3):
            d = np.zeros(3)
            d[i] = h
            plus = so3_log(r.T @ so3_exp(phi + d))
            minus = so3_log(r.T @ so3_exp(phi - d))
            num[:, i] = (plus - minus) / (2 * h)
        np.testing.assert_allclose(jr, num, atol=1e-7)


@pytest.mark.parametrize("angle", ANGLES)
def test_right_jacobian_inverse(angle: float) -> None:
    """J_r^-1 J_r = I, including near pi where the cot(t/2) form stays finite."""
    for phi in _phis(7, angle, 5):
        prod = so3_right_jacobian_inverse(phi) @ so3_right_jacobian(phi)
        np.testing.assert_allclose(prod, np.eye(3), atol=1e-9)


# SE(3) adds the Q block, whose series/closed-form switch is at 0.1 rad.
SE3_ANGLES: list[float] = [*ANGLES, 0.0999, 0.1001]


@pytest.mark.parametrize("angle", SE3_ANGLES)
def test_se3_right_jacobian_finite_difference(angle: float) -> None:
    """Exp(xi + d) ~= Exp(xi) Exp(J_r(xi) d) for SE(3), rotation-first tangent."""
    h = 1e-7
    rng = np.random.default_rng(9)
    for phi in _phis(8, angle, 4):
        xi = np.r_[phi, rng.normal(scale=0.8, size=3)]
        jr = se3_right_jacobian(xi)
        t_inv = se3_inverse(se3_exp(xi))
        num = np.empty((6, 6))
        for i in range(6):
            d = np.zeros(6)
            d[i] = h
            plus = se3_log(t_inv @ se3_exp(xi + d))
            minus = se3_log(t_inv @ se3_exp(xi - d))
            num[:, i] = (plus - minus) / (2 * h)
        np.testing.assert_allclose(jr, num, atol=2e-7)
        np.testing.assert_allclose(se3_right_jacobian_inverse(xi) @ jr, np.eye(6), atol=1e-8)


def test_right_jacobian_small_angle_series() -> None:
    phi = np.array([1e-7, -2e-7, 3e-8])
    np.testing.assert_allclose(so3_right_jacobian(phi), np.eye(3) - 0.5 * hat(phi), atol=1e-14)


@pytest.mark.parametrize("angle", [0.0, 1e-6, 0.5, 3.0, np.pi - 1e-6])
def test_adjoint_identity_and_finite_difference(angle: float) -> None:
    rng = np.random.default_rng(7)
    t = se3_exp(np.concatenate([_phis(7, angle, 1)[0], rng.normal(size=3)]))
    ad = se3_adjoint(t)
    for _ in range(5):
        xi = rng.normal(size=6) * 0.5
        np.testing.assert_allclose(t @ se3_exp(xi) @ se3_inverse(t), se3_exp(ad @ xi), atol=1e-12)
    # Finite difference of xi -> Log(T Exp(xi) T^-1) at xi = 0 gives Ad_T.
    h = 1e-7
    num = np.empty((6, 6))
    for i in range(6):
        d = np.zeros(6)
        d[i] = h
        num[:, i] = (
            se3_log(t @ se3_exp(d) @ se3_inverse(t)) - se3_log(t @ se3_exp(-d) @ se3_inverse(t))
        ) / (2 * h)
    np.testing.assert_allclose(ad, num, atol=1e-6)


def test_right_perturbation_matches_gtsam_retract() -> None:
    """T (+) xi = T Exp(xi) (eq:right-perturbation) equals gtsam Pose3.retract."""
    gtsam = _libs.gtsam()
    rng = np.random.default_rng(8)
    for _ in range(5):
        xi0 = rng.normal(size=6)
        xi = rng.normal(size=6) * 0.3
        t0 = se3_exp(xi0)
        g0 = gtsam.Pose3(t0)
        np.testing.assert_allclose(
            np.asarray(g0.retract(xi).matrix()), t0 @ se3_exp(xi), atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(gtsam.Pose3.Logmap(gtsam.Pose3(t0))), se3_log(t0), atol=1e-10
        )


def test_cumulative_product_matches_loop() -> None:
    rng = np.random.default_rng(9)
    inc = so3_exp(rng.normal(scale=0.1, size=(37, 3)))
    expected = np.empty_like(inc)
    acc = np.eye(3)
    for i in range(inc.shape[0]):
        acc = acc @ inc[i]
        expected[i] = acc
    np.testing.assert_allclose(so3_cumulative_product(inc), expected, atol=1e-12)


@pytest.mark.parametrize("b", [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 2.0, 3.0]])
def test_rotation_between(b: list[float]) -> None:
    rng = np.random.default_rng(10)
    for a in [*rng.normal(size=(5, 3)).tolist(), [0.0, 0.0, 1.0], [0.0, 0.0, -2.0]]:
        r = rotation_between(np.array(a), np.array(b))
        av = np.array(a) / np.linalg.norm(a)
        bv = np.array(b) / np.linalg.norm(b)
        np.testing.assert_allclose(r @ av, bv, atol=1e-12)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("angle", ANGLES)
def test_vector_actions_match_matrices(angle: float) -> None:
    """so3_act, J_r^T action and cross equal their matrix forms (vectorised helpers)."""
    rng = np.random.default_rng(15)
    phi = _phis(16, angle, 10)
    v = rng.normal(size=(10, 3))
    np.testing.assert_allclose(
        so3_act(phi, v), np.einsum("nij,nj->ni", so3_exp(phi), v), atol=1e-14
    )
    jt = np.swapaxes(so3_right_jacobian(phi), 1, 2)
    np.testing.assert_allclose(
        so3_right_jacobian_transpose_act(phi, v), np.einsum("nij,nj->ni", jt, v), atol=1e-14
    )
    np.testing.assert_allclose(cross(phi, v), np.cross(phi, v), atol=1e-15)
    a, b, c = so3_coefficients(phi)
    t = np.linalg.norm(phi, axis=1)
    big = t > 1e-2
    np.testing.assert_allclose(a[big], np.sin(t[big]) / t[big], rtol=1e-12)
    np.testing.assert_allclose(b[big], (1 - np.cos(t[big])) / t[big] ** 2, rtol=1e-12)
    np.testing.assert_allclose(c[big], (t[big] - np.sin(t[big])) / t[big] ** 3, rtol=1e-10)
