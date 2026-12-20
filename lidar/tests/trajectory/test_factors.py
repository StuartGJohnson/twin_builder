"""GTSAM factors, priors and fit_to_poses (spec Chapter 4, implementation box)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from gtsam.utils.numerical_derivative import numericalDerivative11

from twinlidar import _libs
from twinlidar.conventions import GRAVITY, se3_exp, se3_from_rt, so3_exp, so3_log
from twinlidar.synthetic import load_synthetic_config
from twinlidar.synthetic.imu import synthesise_imu
from twinlidar.trajectory import (
    BiasKnots,
    Spline,
    accel_residual,
    evaluate,
    gyro_residual,
    knots_from_poses,
    load_trajectory_config,
)
from twinlidar.trajectory.factors import (
    CLOCK_KEY,
    EXTRINSIC_KEY,
    add_bias_random_walk,
    add_imu_factors,
    bias_key,
    clock_offset_prior,
    extrinsic_prior,
    gauge_prior,
    group_samples,
    insert_bias,
    insert_spline,
    knot_smoothness_factor,
    pose_key,
    pose_sqrt_information,
    spline_accel_factor,
    spline_gyro_factor,
    spline_pose_factor,
)
from twinlidar.trajectory.fit import FitResult, ImuSamples, fit_to_poses, imu_gaps

gtsam: Any = _libs.gtsam()  # Any: GTSAM ships no type stubs

DT_NS = 50_000_000
T0_NS = 1_797_000_000_000_000_000


def _smooth_spline(seed: int, n: int, rot_step: float = 0.05, pos_step: float = 0.03) -> Spline:
    """Random walk with momentum: handheld-like knots (rad, m per knot)."""
    rng = np.random.default_rng(seed)
    w = np.cumsum(rng.normal(0.0, rot_step, (n, 3)), axis=0) * 0.3
    v = np.cumsum(rng.normal(0.0, pos_step, (n, 3)), axis=0) * 0.3
    r = np.empty((n, 3, 3))
    r[0] = so3_exp(rng.normal(0.0, 1.0, 3))
    for k in range(1, n):
        r[k] = r[k - 1] @ so3_exp(w[k])
    return knots_from_poses(T0_NS, DT_NS, r, np.cumsum(v, axis=0))


def test_keys_match_gtsam_symbols() -> None:
    assert pose_key(7) == gtsam.symbol("x", 7)
    assert bias_key(3) == gtsam.symbol("b", 3)
    assert gtsam.symbol("e", 0) == EXTRINSIC_KEY
    assert gtsam.symbol("d", 0) == CLOCK_KEY


def _check_factor_jacobians(factor: Any, values: Any) -> None:
    """Whitened analytic Jacobians against gtsam's numericalDerivative11, per key."""
    lin = factor.linearize(values)
    a = np.asarray(lin.jacobian()[0])
    col = 0
    for key in list(factor.keys()):
        is_pose = gtsam.Symbol(key).chr() == ord("x")
        x0 = values.atPose3(key) if is_pose else values.atConstantBias(key)

        def h(x: Any, key: int = key) -> np.ndarray:
            v = gtsam.Values(values)
            v.update(key, x)
            return np.asarray(factor.whitenedError(v), dtype=np.float64)

        num = numericalDerivative11(h, x0, 1e-6)
        ana = a[:, col : col + 6]
        np.testing.assert_allclose(ana, num, atol=1e-6 * (1.0 + np.abs(num).max()))
        col += 6
    assert col == a.shape[1]


def _bias_grid(t_start: int, n: int, seed: int) -> BiasKnots:
    rng = np.random.default_rng(seed)
    return BiasKnots(
        t0_ns=t_start,
        dt_ns=137_000_000,
        gyro=rng.normal(0.0, 0.01, (n, 3)),
        acc=rng.normal(0.0, 0.1, (n, 3)),
    )


@pytest.mark.parametrize("rot_step", [0.0, 0.05, 1.0])
def test_imu_factor_jacobians_match_numerical_derivative(rot_step: float) -> None:
    sp = _smooth_spline(0, 12, rot_step=rot_step)
    bias = _bias_grid(sp.t_start_ns, 6, 1)
    rng = np.random.default_rng(2)
    t = np.sort(rng.integers(sp.t_start_ns, sp.t_end_ns, 40)).astype(np.int64)
    z = rng.normal(size=(40, 3))
    values = gtsam.Values()
    insert_spline(values, sp)
    insert_bias(values, bias)
    groups = group_samples(sp, t, bias)
    # Some group straddles nothing: every group has 4 pose and 2 bias keys.
    for g in groups[:4]:
        for f in (
            spline_gyro_factor(sp, bias, g, t, z, 0.02),
            spline_accel_factor(sp, bias, g, t, z, 0.3, GRAVITY),
        ):
            assert len(f.keys()) == 6
            _check_factor_jacobians(f, values)


def test_pose_factor_jacobians_match_numerical_derivative() -> None:
    sp = _smooth_spline(3, 12, rot_step=0.5)
    rng = np.random.default_rng(4)
    t = np.sort(rng.integers(sp.t_start_ns, sp.t_end_ns, 30)).astype(np.int64)
    st = evaluate(sp, t)
    poses = se3_from_rt(st.r, st.p) @ se3_exp(rng.normal(0.0, 0.2, (30, 6)))
    cov = np.diag(np.r_[np.full(3, 0.01), np.full(3, 0.02)] ** 2)
    cov = np.broadcast_to(cov, (30, 6, 6))
    w = pose_sqrt_information(cov)
    np.testing.assert_allclose(np.swapaxes(w, 1, 2) @ w, np.linalg.inv(cov), rtol=1e-12)
    values = gtsam.Values()
    insert_spline(values, sp)
    for g in group_samples(sp, t)[:4]:
        _check_factor_jacobians(spline_pose_factor(sp, g, t, poses, w), values)


def _constant_rate_spline(n: int) -> Spline:
    """Constant angular velocity about a fixed axis and constant linear velocity:
    every second difference of eq:knot-smooth is exactly zero."""
    w = np.array([0.4, -0.3, 0.8]) * 0.05  # rad per knot
    v = np.array([0.6, 0.2, -0.1]) * 0.05  # m per knot
    r0 = so3_exp(np.array([0.3, 2.3, -0.4]))
    r = np.stack([r0 @ so3_exp(k * w) for k in range(n)])
    return knots_from_poses(T0_NS, DT_NS, r, np.arange(n)[:, None] * v)


@pytest.mark.parametrize("rot_step", [0.0, 0.05, 1.0])
def test_knot_smoothness_factor_jacobians_and_sigmas(rot_step: float) -> None:
    sp = _smooth_spline(9, 6, rot_step=rot_step)
    values = gtsam.Values()
    insert_spline(values, sp)
    cfg = load_trajectory_config().fit
    f = knot_smoothness_factor(2, 0.05, cfg.smooth_rot_sigma_rad_s2, cfg.smooth_acc_sigma_m_s2)
    assert list(f.keys()) == [pose_key(1), pose_key(2), pose_key(3)]
    sig = np.asarray(f.noiseModel().sigmas())
    np.testing.assert_allclose(sig, np.r_[np.full(3, 20 * 0.05**2), np.full(3, 20 * 0.05**2)])
    _check_factor_jacobians(f, values)


def _noise_free_session(
    duration_s: float = 3.0, constant_rate: bool = False
) -> tuple[Spline, Any, BiasKnots]:
    cfg = load_synthetic_config()
    # Defined interval (N-3) dt = duration_s: the IMU covers the whole spline.
    n = round(duration_s / 0.05) + 3
    sp = _constant_rate_spline(n) if constant_rate else _smooth_spline(5, n)
    rng = np.random.default_rng(0)
    imu = synthesise_imu(cfg.imu, sp, sp.t_start_ns, duration_s, rng, noise=False)
    dtb = int(imu.bias_t_ns[1] - imu.bias_t_ns[0])
    bias = BiasKnots(int(imu.bias_t_ns[0]), dtb, imu.bias_gyro, imu.bias_acc)
    return sp, imu, bias


def test_imu_residuals_vanish_on_noise_free_synthetic_data() -> None:
    """Implementation box: IMU residuals vanish on noise-free data from a known spline."""
    sp, imu, bias = _noise_free_session()
    rg = gyro_residual(sp, bias, imu.t_ns, imu.gyro).r
    ra = accel_residual(sp, bias, imu.t_ns, imu.acc, GRAVITY).r
    assert imu.t_ns.shape[0] == 750 and int(imu.t_ns[-1]) < sp.t_end_ns
    assert float(np.abs(rg).max()) < 1e-12
    assert float(np.abs(ra).max()) < 1e-11
    # And the grouped factors see zero error at the truth.
    cfg = load_trajectory_config()
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    insert_spline(values, sp)
    insert_bias(values, bias)
    n_groups = add_imu_factors(graph, sp, bias, imu.t_ns, imu.gyro, imu.acc, cfg.imu_noise, GRAVITY)
    assert n_groups >= 60
    assert float(graph.error(values)) < 1e-12


def test_bias_random_walk_covariance() -> None:
    cfg = load_trajectory_config()
    bias = _bias_grid(T0_NS, 3, 0)
    graph = gtsam.NonlinearFactorGraph()
    add_bias_random_walk(graph, bias, cfg.imu_noise)
    assert graph.size() == 2
    sig = np.asarray(graph.at(0).noiseModel().sigmas())
    s = np.sqrt(bias.dt_ns * 1e-9)
    np.testing.assert_allclose(sig[:3], cfg.imu_noise.acc_bias_walk * s)
    np.testing.assert_allclose(sig[3:], cfg.imu_noise.gyro_bias_walk * s)
    values = gtsam.Values()
    insert_bias(values, bias)
    # r_b = b_1 - b_0 in [acc; gyro] order.
    err = np.asarray(graph.at(0).unwhitenedError(values))
    np.testing.assert_allclose(err[:3], bias.acc[1] - bias.acc[0], atol=1e-15)
    np.testing.assert_allclose(err[3:], bias.gyro[1] - bias.gyro[0], atol=1e-15)


def test_gauge_prior_frees_world_roll_pitch_only() -> None:
    """sec:gauge: yaw and position pinned, roll and pitch about world axes loose."""
    cfg = load_trajectory_config().priors
    # A tilted knot: body z is far from world z (as with the 135 deg mount).
    t0 = se3_from_rt(so3_exp(np.array([0.3, 2.3, -0.4])), np.array([0.1, -0.2, 0.3]))
    factor = gauge_prior(t0, cfg)
    vals = gtsam.Values()

    def err(t: np.ndarray) -> float:
        vals.clear()
        vals.insert(pose_key(0), gtsam.Pose3(t))
        return float(factor.error(vals))

    assert err(t0) < 1e-20
    # The noise model is exactly eq:gauge-prior.
    r0 = t0[:3, :3]
    lam = np.zeros((6, 6))
    tilt, yaw = cfg.gauge_tilt_sigma_rad, cfg.gauge_yaw_sigma_rad
    lam[:3, :3] = r0.T @ np.diag([tilt**-2, tilt**-2, yaw**-2]) @ r0
    lam[3:, 3:] = np.eye(3) * cfg.gauge_position_sigma_m**-2
    sqrt_info = np.asarray(factor.noiseModel().R())
    np.testing.assert_allclose(sqrt_info.T @ sqrt_info, lam, rtol=1e-9, atol=1e-6)
    eps = 1e-3

    def world_rot(axis: int) -> np.ndarray:
        w = np.zeros(3)
        w[axis] = eps
        return se3_from_rt(so3_exp(w) @ t0[:3, :3], t0[:3, 3])

    loose = 0.5 * (eps / cfg.gauge_tilt_sigma_rad) ** 2
    tight = 0.5 * (eps / cfg.gauge_yaw_sigma_rad) ** 2
    np.testing.assert_allclose(err(world_rot(0)), loose, rtol=1e-3)
    np.testing.assert_allclose(err(world_rot(1)), loose, rtol=1e-3)
    np.testing.assert_allclose(err(world_rot(2)), tight, rtol=1e-3)
    moved = t0.copy()
    moved[:3, 3] += [0.0, 0.0, eps]
    np.testing.assert_allclose(err(moved), 0.5 * (eps / cfg.gauge_position_sigma_m) ** 2, rtol=1e-3)


def test_extrinsic_and_clock_priors() -> None:
    cfg = load_trajectory_config().priors
    t_bl = se3_from_rt(np.eye(3), np.array([0.007698, 0.014655, -0.00667]))
    fe = extrinsic_prior(t_bl, cfg)
    sig = np.asarray(fe.noiseModel().sigmas())
    np.testing.assert_allclose(sig[:3], np.radians(0.5))
    np.testing.assert_allclose(sig[3:], 0.005)
    assert fe.keys()[0] == EXTRINSIC_KEY
    fd = clock_offset_prior(cfg)
    vals = gtsam.Values()
    vals.insert(CLOCK_KEY, np.array([0.005]))
    np.testing.assert_allclose(fd.error(vals), 0.5)  # one sigma


def _sample_poses(sp: Spline, rate_hz: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    step = round(1e9 / rate_hz)
    t = np.arange(sp.t_start_ns + 3_000_000, sp.t_end_ns, step, dtype=np.int64)
    t = t + rng.integers(-1_000_000, 1_000_000, t.shape[0])  # off the knot grid
    st = evaluate(sp, t)
    return t, se3_from_rt(st.r, st.p)


def _spline_error(fit: Spline, truth: Spline, t: np.ndarray) -> tuple[float, float]:
    a, b = evaluate(fit, t), evaluate(truth, t)
    rot = float(np.linalg.norm(so3_log(np.swapaxes(a.r, 1, 2) @ b.r), axis=1).max())
    return rot, float(np.linalg.norm(a.p - b.p, axis=1).max())


def _fit_with_imu(
    sp: Spline, imu: Any, bias: BiasKnots, keep: np.ndarray | None = None
) -> FitResult:
    t, poses = _sample_poses(sp, 10.0, 1)
    k = np.ones(imu.t_ns.shape[0], dtype=bool) if keep is None else keep
    return fit_to_poses(
        t,
        poses,
        load_trajectory_config(),
        imu=ImuSamples(imu.t_ns[k], imu.gyro[k], imu.acc[k]),
        bias_t0_ns=int(bias.t0_ns),
        grid=(sp.t0_ns, sp.n_knots),
    )


def _query(t: np.ndarray) -> np.ndarray:
    """500 integer times spanning [t[0], t[-1]] (exact int64 arithmetic)."""
    return t[0] + np.arange(500, dtype=np.int64) * ((t[-1] - t[0]) // 499)


def test_fit_to_poses_exact_on_constant_rate_motion_with_imu() -> None:
    """sec:spline-fit with 10 Hz poses + noise-free 250 Hz IMU. Constant angular and
    linear velocity make eq:knot-smooth exactly zero, so the truth is the minimum."""
    sp, imu, bias = _noise_free_session(3.0, constant_rate=True)
    res = _fit_with_imu(sp, imu, bias)
    assert res.imu_used == 750 and res.flags == ()
    assert res.final_error < 1e-10 < res.initial_error
    rot, pos = _spline_error(res.spline, sp, _query(_sample_poses(sp, 10.0, 1)[0]))
    assert rot < 1e-7 and pos < 1e-7, (rot, pos)
    # Biases: truth is linear between its knots; the fit's knots lie on the same grid.
    n = res.bias.n_knots
    np.testing.assert_allclose(res.bias.gyro, bias.gyro[:n], atol=1e-7)
    np.testing.assert_allclose(res.bias.acc, bias.acc[:n], atol=1e-5)


def test_fit_to_poses_smoothing_bias_negligible_with_imu() -> None:
    """Curved handheld-like motion (up to 16 rad/s^2, 10 m/s^2): eq:knot-smooth with
    sigma 20 is negligible where IMU data exists. Measured 5.4 urad, 8.6 um."""
    sp, imu, bias = _noise_free_session(3.0)
    res = _fit_with_imu(sp, imu, bias)
    rot, pos = _spline_error(res.spline, sp, _query(_sample_poses(sp, 10.0, 1)[0]))
    assert rot < 2e-5 and pos < 2e-5, (rot, pos)
    n = res.bias.n_knots
    np.testing.assert_allclose(res.bias.gyro, bias.gyro[:n], atol=1e-5)
    np.testing.assert_allclose(res.bias.acc, bias.acc[:n], atol=1e-4)


def test_fit_to_poses_bridges_imu_gap() -> None:
    """A 0.5 s IMU dropout is flagged (> 0.2 s) and bridged by eq:knot-smooth with the
    10 Hz poses. Measured inside the gap: 6.3 mrad, 1.9 mm."""
    sp, imu, bias = _noise_free_session(3.0)
    lo, hi = sp.t_start_ns + 1_200_000_000, sp.t_start_ns + 1_700_000_000
    keep = (imu.t_ns < lo) | (imu.t_ns >= hi)
    res = _fit_with_imu(sp, imu, bias, keep)
    assert res.flags == ("imu_gap",)
    assert res.imu_gaps_ns.shape == (1, 2)
    before, after = imu.t_ns[keep][imu.t_ns[keep] < lo][-1], imu.t_ns[keep][imu.t_ns[keep] >= hi][0]
    np.testing.assert_array_equal(res.imu_gaps_ns[0], [before, after])
    rot, pos = _spline_error(res.spline, sp, _query(np.array([before, after])))
    assert rot < 0.015 and pos < 0.005, (rot, pos)


def test_fit_to_poses_without_imu() -> None:
    """Poses alone (40 Hz, faster than the knots). Exact on constant-rate motion; on
    curved motion eq:knot-smooth pulls against the 1 cm / 0.01 rad pose sigmas
    (measured 2.9 mrad, 1.9 mm)."""
    cfg = load_trajectory_config()
    for constant_rate, bound in ((True, 1e-7), (False, 5e-3)):
        sp = _constant_rate_spline(50) if constant_rate else _smooth_spline(8, 50)
        t, poses = _sample_poses(sp, 40.0, 2)
        res = fit_to_poses(t, poses, cfg, grid=(sp.t0_ns, sp.n_knots))
        assert res.imu_used == 0 and res.bias.n_knots == 0
        # No IMU at all: the whole interval is one flagged gap.
        assert res.flags == ("imu_gap",)
        np.testing.assert_array_equal(res.imu_gaps_ns, [[sp.t_start_ns, sp.t_end_ns]])
        rot, pos = _spline_error(res.spline, sp, _query(t))
        assert rot < bound and pos < bound, (constant_rate, rot, pos)


def test_imu_gaps_include_uncovered_ends() -> None:
    t = np.array([150, 200, 300, 800, 850], dtype=np.int64)
    gaps = imu_gaps(0, 1200, t, 200e-9)
    np.testing.assert_array_equal(gaps, [[300, 800], [850, 1200]])
    np.testing.assert_array_equal(imu_gaps(0, 100, t[:0], 1e-9), [[0, 100]])
    assert imu_gaps(0, 1000, t, 1e-6).shape == (0, 2)


def test_fit_to_poses_default_grid_off_truth_grid() -> None:
    """A grid not aligned with the truth's cannot reproduce it exactly, but with
    IMU and 10 Hz poses the fit stays within 1 mm / 1 mrad on handheld motion."""
    sp, imu, _ = _noise_free_session(3.0)
    cfg = load_trajectory_config()
    t, poses = _sample_poses(sp, 10.0, 1)
    res = fit_to_poses(t, poses, cfg, imu=ImuSamples(imu.t_ns, imu.gyro, imu.acc))
    assert res.spline.t0_ns == int(t[0]) - sp.dt_ns
    rot, pos = _spline_error(res.spline, sp, _query(t))
    assert rot < 1e-3 and pos < 1e-3, (rot, pos)


def test_fit_to_poses_rejects_bad_input() -> None:
    cfg = load_trajectory_config()
    with pytest.raises(ValueError):
        fit_to_poses(np.array([T0_NS], dtype=np.int64), np.eye(4)[None], cfg)
    with pytest.raises(ValueError):
        fit_to_poses(np.array([T0_NS, T0_NS], dtype=np.int64), np.stack([np.eye(4)] * 2), cfg)
    t = np.array([T0_NS, T0_NS + 10**8], dtype=np.int64)
    with pytest.raises(ValueError):
        fit_to_poses(t, np.stack([np.eye(4)] * 2), cfg, grid=(T0_NS, 6))
