"""Plane refinement units: residuals, voxel map, free space and the inner solve.

The NumPy functions are checked against definitions and finite differences; the C++
extension is checked against the NumPy functions (sec:language-split).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from jaxtyping import Float64

from twinlidar import _libs
from twinlidar.conventions import GRAVITY, se3_exp, se3_from_rt, so3_exp
from twinlidar.plane_refinement.config import load_plane_refinement_config
from twinlidar.plane_refinement.freespace import (
    free_space_votes,
    judge_segments,
    support_cells,
    through_counts_numpy,
)
from twinlidar.plane_refinement.motion import (
    build_cells,
    cell_passes,
    cell_passes_numpy,
    classify_cells,
)
from twinlidar.plane_refinement.refine import associate, huber_weight
from twinlidar.plane_refinement.residuals import (
    PlaneTerms,
    limit_groups,
    place_returns,
    place_returns_numpy,
    plane_blocks,
    plane_blocks_numpy,
)
from twinlidar.plane_refinement.solver import Priors, Problem, State, solve_inner
from twinlidar.plane_refinement.voxels import (
    NoiseModel,
    PlaneMap,
    Rays,
    build_leaves,
    build_leaves_numpy,
    weighted_pca,
)
from twinlidar.trajectory import (
    BiasKnots,
    Spline,
    evaluate,
    knots_from_poses,
    load_trajectory_config,
)
from twinlidar.trajectory.fit import ImuSamples

DT_NS = 50_000_000
T0_NS = 1_797_000_000_000_000_000
NOISE = NoiseModel(0.01, 1.5e-3)
CFG = load_plane_refinement_config()
STEPS: list[float] = [0.0, 1e-9, 9.99e-3, 0.3, np.pi - 1e-3]
T_BL: np.ndarray = se3_exp(np.array([0.1, 0.8, -0.2, 0.02, -0.03, 0.1]))


def test_extension_is_built() -> None:
    """Without it the comparisons below would compare NumPy with itself."""
    assert _libs.core() is not None


def _spline(step: float, n: int = 12, seed: int = 0) -> Spline:
    rng = np.random.default_rng(seed)
    r = [so3_exp(rng.normal(size=3))]
    for _ in range(n - 1):
        axis = rng.normal(size=3)
        r.append(r[-1] @ so3_exp(axis / np.linalg.norm(axis) * step))
    p = np.cumsum(rng.normal(scale=0.05, size=(n, 3)), axis=0)
    return knots_from_poses(T0_NS, DT_NS, np.array(r), p)


def _unit(rng: np.random.Generator, n: int) -> Float64[np.ndarray, "N 3"]:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _terms(sp: Spline, n: int, seed: int = 1) -> PlaneTerms:
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(sp.t_start_ns + 10**7, sp.t_end_ns - 10**7, n)).astype(np.int64)
    return PlaneTerms(
        t,
        rng.uniform(-4.0, 4.0, (n, 3)),
        _unit(rng, n),
        rng.uniform(-4.0, 4.0, (n, 3)),
        rng.uniform(1.0, 100.0, n),
    )


# --- eq:evm, eq:evm-gradient ------------------------------------------------------------


def test_evm_gradient_matches_finite_differences() -> None:
    """Implementation box: eq:evm-gradient against finite differences of eq:evm."""
    rng = np.random.default_rng(0)
    n = 40
    x = rng.normal(size=(n, 3)) * np.array([0.3, 0.2, 0.01]) @ so3_exp(np.array([0.4, 0.2, 0.9]))
    w = rng.uniform(0.5, 2.0, n) * 1e4

    def e_v(y: Float64[np.ndarray, "N 3"]) -> float:
        ws, _, lam, _ = weighted_pca(y, np.zeros(n, dtype=np.int64), w, 1)
        return float(lam[0, 0] * ws[0])

    _, centre, _, vec = weighted_pca(x, np.zeros(n, dtype=np.int64), w, 1)
    normal = vec[0, :, 0]
    analytic = 2.0 * (w * ((x - centre[0]) @ normal))[:, None] * normal
    numeric = np.zeros_like(x)
    h = 1e-6
    for i in range(n):
        for a in range(3):
            d = np.zeros_like(x)
            d[i, a] = h
            numeric[i, a] = (e_v(x + d) - e_v(x - d)) / (2 * h)
    np.testing.assert_allclose(numeric, analytic, atol=1e-5 * np.abs(analytic).max())


# --- Returns in the world and the grouped normal equations ------------------------------


@pytest.mark.parametrize("step", STEPS)
def test_place_returns_extension_matches_numpy(step: float) -> None:
    sp = _spline(step)
    t = _terms(sp, 500)
    a = place_returns(sp, t.t_ns, t.x_l, T_BL, 1.234e-3)
    b = place_returns_numpy(sp, t.t_ns, t.x_l, T_BL, 1.234e-3)
    for f in ("x", "o", "u", "r"):
        np.testing.assert_allclose(getattr(a, f), getattr(b, f), atol=1e-11, err_msg=f)


def test_place_returns_rejects_times_outside_the_spline() -> None:
    sp = _spline(0.1)
    with pytest.raises(ValueError, match="outside"):
        place_returns(sp, np.array([sp.t_end_ns + 1], dtype=np.int64), np.ones((1, 3)), T_BL, 0.0)


@pytest.mark.parametrize("calibrate", [False, True])
@pytest.mark.parametrize("step", STEPS)
def test_plane_blocks_extension_matches_numpy(step: float, calibrate: bool) -> None:
    sp = _spline(step)
    t = _terms(sp, 700)
    a = plane_blocks(sp, t, T_BL, -2e-3, calibrate)
    b = plane_blocks_numpy(sp, t, T_BL, -2e-3, calibrate)
    assert a.shape == (sp.n_knots, 32 if calibrate else 25, 32 if calibrate else 25)
    np.testing.assert_allclose(a, b, atol=1e-9 * np.abs(b).max())


@pytest.mark.parametrize("step", STEPS)
def test_plane_blocks_match_finite_differences(step: float) -> None:
    """[J r]^T [J r] of one interval from residuals differentiated numerically in all 31
    columns (eq:p2plane, sec:point-jacobians)."""
    sp = _spline(step)
    k, n = 4, 40
    rng = np.random.default_rng(3)
    t0 = sp.t0_ns + k * sp.dt_ns
    t = np.sort(rng.integers(t0 + 10**6, t0 + sp.dt_ns - 10**6, n)).astype(np.int64)
    base = _terms(sp, n)
    terms = PlaneTerms(t, base.x_l, base.normal, base.centre, base.sqrt_w / 50.0)

    def residual(d: Float64[np.ndarray, "31"]) -> Float64[np.ndarray, " N"]:
        r, p = sp.r.copy(), sp.p.copy()
        for i in range(4):
            m = se3_from_rt(r[k - 1 + i], p[k - 1 + i]) @ se3_exp(d[6 * i : 6 * i + 6])
            r[k - 1 + i], p[k - 1 + i] = m[:3, :3], m[:3, 3]
        q = Spline(sp.t0_ns, sp.dt_ns, r, p)
        x = place_returns_numpy(q, t, terms.x_l, T_BL @ se3_exp(d[24:30]), 1e-3 + d[30]).x
        return terms.sqrt_w * np.einsum("ni,ni->n", terms.normal, x - terms.centre)

    h = 1e-6
    cols = [(residual(h * e) - residual(-h * e)) / (2 * h) for e in np.eye(31)]
    jr = np.stack([*cols, residual(np.zeros(31))], axis=1)
    expected = jr.T @ jr
    got = plane_blocks(sp, terms, T_BL, 1e-3, True)
    np.testing.assert_allclose(got[k], expected, atol=2e-6 * np.abs(expected).max())
    assert not np.any(np.delete(got, k, axis=0))


def test_limit_groups_keeps_a_stable_draw() -> None:
    rng = np.random.default_rng(0)
    n = 5000
    leaf, k = rng.integers(0, 7, n).astype(np.int64), rng.integers(1, 9, n).astype(np.int64)
    ok = rng.random(n) < 0.8
    pr = rng.permutation(n).astype(np.int64)
    keep = limit_groups(leaf, k, ok, pr, 20)
    assert np.all(ok[keep]) and np.all(np.diff(keep) > 0)
    for v in range(7):
        for i in range(1, 9):
            group = np.flatnonzero(ok & (leaf == v) & (k == i))
            expected = np.sort(group[np.argsort(pr[group])[:20]])
            np.testing.assert_array_equal(keep[(leaf[keep] == v) & (k[keep] == i)], expected)


# --- Adaptive voxels --------------------------------------------------------------------


def _room(n: int, seed: int = 0) -> Rays:
    """Noisy returns of a 4 x 3 x 2.5 m box room seen from points near its centre."""
    rng = np.random.default_rng(seed)
    half = np.array([2.0, 1.5, 1.25])
    o = rng.uniform(-0.5, 0.5, (n, 3))
    u = _unit(rng, n)
    r = np.min((np.sign(u) * half - o) / u, axis=1)
    d = rng.normal(size=(n, 3))  # eq:point-cov: sigma_r along the ray, sigma_perp r across it
    across = d - np.einsum("ni,ni->n", d, u)[:, None] * u
    x = o + r[:, None] * u + NOISE.sigma_perp_rad * r[:, None] * across
    x = x + NOISE.sigma_r_m * np.einsum("ni,ni->n", d, u)[:, None] * u
    r = np.linalg.norm(x - o, axis=1)
    return Rays(x, o, (x - o) / r[:, None], r)


@pytest.mark.parametrize("root_m", [2.0, 0.5])
def test_build_leaves_extension_matches_numpy(root_m: float) -> None:
    rays = _room(40_000)
    use = np.random.default_rng(1).random(40_000) < 0.95
    a = build_leaves(rays, use, root_m, CFG.voxels, NOISE)
    b = build_leaves_numpy(rays, use, root_m, CFG.voxels, NOISE)
    assert a.n_leaves == b.n_leaves > 10
    np.testing.assert_array_equal(a.leaf >= 0, b.leaf >= 0)
    # Leaf order differs: match the leaves through the returns they hold.
    on = b.leaf >= 0
    to_a = np.full(b.n_leaves, -1, dtype=np.int64)
    to_a[b.leaf[on]] = a.leaf[on]
    np.testing.assert_array_equal(to_a[b.leaf[on]], a.leaf[on])
    np.testing.assert_array_equal(a.n[to_a], b.n)
    for f in ("lo", "size", "centre", "lam"):
        np.testing.assert_allclose(getattr(a, f)[to_a], getattr(b, f), atol=1e-10, err_msg=f)
    np.testing.assert_allclose(a.weight[to_a], b.weight, rtol=1e-9)
    dot = np.abs(np.einsum("vi,vi->v", a.normal[to_a], b.normal))
    np.testing.assert_allclose(dot, 1.0, atol=1e-10)


def test_leaves_are_planar_and_as_thick_as_the_noise() -> None:
    """eq:planarity, eq:normal-variance: single-wall leaves have the predicted RMS."""
    rays = _room(200_000)
    m = build_leaves(rays, np.ones(200_000, dtype=bool), 0.5, CFG.voxels, NOISE)
    axis = np.abs(m.normal).max(axis=1) > 0.999
    assert np.count_nonzero(axis) > 100
    assert abs(float(np.median((m.rms / m.expected_rms)[axis])) - 1.0) < 0.02
    assert np.all(m.n >= CFG.voxels.min_points)
    x, lo = rays.x[m.leaf >= 0], m.lo[m.leaf[m.leaf >= 0]]
    size = m.size[m.leaf[m.leaf >= 0], None]
    assert np.all((x >= lo - 1e-9) & (x <= lo + size + 1e-9))


# --- Association ------------------------------------------------------------------------


def _wall(size: float = 1.0) -> PlaneMap:
    """One leaf [0, size)^3 with the plane x = 0.5 size, support everywhere via its points."""
    return PlaneMap(
        root_m=size,
        lo=np.zeros((1, 3)),
        size=np.array([size]),
        centre=np.full((1, 3), 0.5 * size),
        normal=np.array([[1.0, 0.0, 0.0]]),
        lam=np.array([[1e-4, 0.08, 0.08]]),
        n=np.array([100]),
        weight=np.array([1e6]),
        leaf=np.zeros(0, dtype=np.int64),
    )


def test_gate_rejects_far_and_grazing_returns() -> None:
    """|e| <= 3 sigma_n and incidence <= 80 deg."""
    x = np.array([[0.5 + 0.029, 0.5, 0.5], [0.5 + 0.031, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5] * 3])
    deg = np.radians([0.0, 0.0, 79.0, 81.0])
    u = np.c_[np.cos(deg), np.sin(deg), np.zeros(4)]
    rays = Rays(x, x - u, u, np.ones(4))
    m = replace(_wall(), leaf=np.zeros(4, dtype=np.int64))
    a = associate(rays, m, np.zeros(1, dtype=bool), CFG.association, NOISE)
    assert a.inlier.tolist() == [True, False, True, False]
    assert a.outlier.tolist() == [False, True, False, True]
    flagged = associate(rays, m, np.ones(1, dtype=bool), CFG.association, NOISE)
    assert not flagged.inlier.any() and not flagged.outlier.any()


def test_huber_weight_is_one_up_to_the_knee() -> None:
    """omega = 1 while the RMS residual is below 2 sigma, then 2 sigma / RMS."""
    base = _wall()
    for rms_sigma, expected in ((1.0, 1.0), (1.99, 1.0), (4.0, 0.5)):
        lam0 = rms_sigma**2 * base.n[0] / base.weight[0]
        m = replace(base, lam=np.array([[lam0, 0.08, 0.08]]))
        assert huber_weight(m, 2.0)[0] == pytest.approx(expected, rel=1e-9)


# --- Free space -------------------------------------------------------------------------


def test_through_counts_extension_matches_numpy() -> None:
    """Room walls plus a wall fragment in the middle that most rays cross."""
    rays = _room(30_000)
    rng = np.random.default_rng(5)
    extra = np.c_[rng.normal(0.8, 0.005, 3000), rng.uniform(-0.6, 0.6, (3000, 2))]
    o = np.zeros((3000, 3))
    d = np.linalg.norm(extra, axis=1)
    rays = Rays(
        np.r_[rays.x, extra], np.r_[rays.o, o], np.r_[rays.u, extra / d[:, None]], np.r_[rays.r, d]
    )
    m = build_leaves(rays, np.ones(33_000, dtype=bool), 1.0, CFG.voxels, NOISE)
    votes = free_space_votes(
        m, rays, np.arange(33_000), CFG.free_space, NOISE, CFG.voxels.grid_offset_m
    )
    ref = through_counts_numpy(
        m, support_cells(m, rays.x, CFG.free_space.subcell_m), rays, CFG.free_space, NOISE
    )
    np.testing.assert_array_equal(votes.through, ref)
    fragment = np.unique(m.leaf[30_000:][m.leaf[30_000:] >= 0])
    inner = fragment[np.abs(m.centre[fragment, 0] - 0.8) < 0.02]
    assert inner.shape[0] > 0 and np.all(votes.flagged[inner])
    walls = np.any(np.abs(np.abs(m.centre) - np.array([2.0, 1.5, 1.25])) < 0.01, axis=1)
    assert np.count_nonzero(walls) > 20 and not np.any(votes.flagged[walls])


def test_votes_count_hits_from_the_ray_subsample() -> None:
    """hit_v holds subsampled returns only, so f_v does not depend on point density."""
    rays = _room(30_000)
    m = build_leaves(rays, np.ones(30_000, dtype=bool), 1.0, CFG.voxels, NOISE)
    sub = np.arange(0, 30_000, 3)
    votes = free_space_votes(m, rays, sub, CFG.free_space, NOISE, CFG.voxels.grid_offset_m)
    leaf = m.leaf[sub]
    np.testing.assert_array_equal(votes.hit, np.bincount(leaf[leaf >= 0], minlength=m.n_leaves))


def test_judge_segments_needs_both_conditions() -> None:
    """Misplaced: q_S > 0.25 of the flagged returns, and g_S > 0.25 of the leaves that hold
    any of the segment's returns flagged."""
    leaf = np.repeat(np.arange(10), 10).astype(np.int64)
    seg = np.repeat([0] * 4 + [1] * 6, 10).astype(np.int64)

    def flags(*leaves: int) -> np.ndarray:
        f = np.zeros(10, dtype=bool)
        f[list(leaves)] = True
        return f

    v = judge_segments(leaf, seg, flags(0, 1), 2, CFG.free_space)
    assert v.misplaced.tolist() == [True, False]
    assert v.held.tolist() == [4, 6] and v.held_flagged.tolist() == [2, 0]
    # One of four leaves is not above 0.25.
    assert not judge_segments(leaf, seg, flags(0), 2, CFG.free_space).misplaced.any()
    # Two segments can fall together ...
    both = judge_segments(leaf, seg, flags(0, 1, 4, 5), 2, CFG.free_space)
    assert both.misplaced.tolist() == [True, True]
    # ... and one with a small share of the flagged returns does not.
    share = judge_segments(leaf, seg, flags(0, 1, 4, 5, 6, 7, 8, 9), 2, CFG.free_space)
    assert share.misplaced.tolist() == [False, True]
    # A leaf counts for every segment with a return in it.
    seg[0] = 1
    assert judge_segments(leaf, seg, flags(0), 2, CFG.free_space).held.tolist() == [4, 7]


# --- Motion check -----------------------------------------------------------------------


def test_cell_passes_extension_matches_numpy() -> None:
    rays = _room(20_000, seed=3)
    rng = np.random.default_rng(4)
    x = rng.uniform(-1.0, 1.0, (4000, 3))
    x[:1500] = 0.1 * np.round(x[:1500], 1) + 0.6  # some dense cells
    cfg = CFG.motion
    off = CFG.voxels.grid_offset_m
    cells = build_cells(x, rng.random(4000) < 0.9, cfg.cell_m, off)
    assert np.all(cells.x >= np.repeat(cells.lo, np.diff(cells.start), axis=0) - 1e-9)
    ray, cell = cell_passes(cells, rays, cfg, off)
    ray_np, cell_np = cell_passes_numpy(cells, rays, cfg)
    assert ray.shape[0] > 500
    np.testing.assert_array_equal(ray, ray_np)
    order = np.lexsort((cell, ray))
    np.testing.assert_array_equal(cell[order], cell_np)


def test_cell_passes_needs_a_near_return_and_a_far_end() -> None:
    """Through the empty part of a cell, or ending just behind it, does not count."""
    off, cfg = 0.0, CFG.motion
    bar = np.array([[0.55, 0.05, 0.05]])
    cells = build_cells(bar, np.ones(1, dtype=bool), cfg.cell_m, off)
    u = np.tile([1.0, 0.0, 0.0], (4, 1))
    o = np.array([[0.0, 0.05, 0.05], [0.0, 0.05, 0.065], [0.0, 0.05, 0.075], [0.0, 0.05, 0.05]])
    r = np.array([1.0, 1.0, 1.0, 0.75])
    for f in (
        cell_passes(cells, Rays(o + r[:, None] * u, o, u, r), cfg, off),
        cell_passes_numpy(cells, Rays(o + r[:, None] * u, o, u, r), cfg),
    ):
        assert f[0].tolist() == [0, 1]


@pytest.mark.parametrize(
    ("bins", "moving"),
    [
        ([(8, 0), (0, 9)], True),  # occupied, then empty
        ([(8, 2), (0, 9)], True),  # h = 4 p still counts as occupied
        ([(8, 0), (0, 7)], False),  # too few passes for an empty bin: mixed
        ([(8, 0), (5, 5), (0, 9)], False),  # a third of the bins mixed
        ([(8, 0), (5, 5), (0, 9), (0, 9), (0, 9)], True),  # a fifth mixed
        ([(8, 0), (5, 5), (0, 9), (0, 9)], False),  # a quarter is not fewer than a quarter
        ([(8, 0), (2, 2), (0, 9)], True),  # h + p < 5 is not classified
        ([(8, 0), (9, 1)], False),  # never empty
        ([(0, 9), (0, 9)], False),  # never occupied
    ],
)
def test_motion_rule(bins: list[tuple[int, int]], moving: bool) -> None:
    """Bin classes and rule of sec:motion-check, for the second of two cells."""
    n = 10
    hit = np.concatenate([np.full(h, n + b) for b, (h, _) in enumerate(bins)]).astype(np.int64)
    through = np.concatenate([np.full(p, n + b) for b, (_, p) in enumerate(bins)]).astype(np.int64)
    assert classify_cells(hit, through, 2, n, CFG.motion)[3].tolist() == [False, moving]


# --- Inner solve ------------------------------------------------------------------------


def _problem_input(
    n_knots: int = 40, first_return_s: float = 0.0
) -> tuple[State, PlaneTerms, ImuSamples, Priors]:
    """A tilted, moving body between three orthogonal planes, noise-free IMU at rest rates."""
    rng = np.random.default_rng(0)
    r0 = so3_exp(np.array([0.0, np.pi / 4, 0.0]))
    r = np.array([r0 @ so3_exp(0.2 * np.sin(0.2 * k) * np.ones(3)) for k in range(n_knots)])
    p = np.c_[0.3 * np.sin(0.1 * np.arange(n_knots)), np.zeros((n_knots, 2))]
    sp = knots_from_poses(T0_NS, DT_NS, r, p)
    n = 6000
    lo = sp.t_start_ns + round(first_return_s * 1e9)
    t = np.sort(rng.integers(lo, sp.t_end_ns - 10**7, n)).astype(np.int64)
    normal = np.eye(3)[rng.integers(0, 3, n)]
    centre = 2.0 * normal
    x_l = _unit(rng, n) * 2.0
    x_w = place_returns_numpy(sp, t, x_l, T_BL, 0.0).x
    # Move each return onto its plane along the plane's normal, in L at its own pose.
    gap = np.einsum("ni,ni->n", normal, centre - x_w)[:, None] * normal
    eps = 1e-3
    jac = [(place_returns_numpy(sp, t, x_l + eps * e, T_BL, 0.0).x - x_w) / eps for e in np.eye(3)]
    x_l = x_l + np.einsum("ani,ni->na", np.array(jac), gap)
    t_imu = np.arange(sp.t_start_ns, sp.t_end_ns, 4_000_000, dtype=np.int64)
    st = evaluate(sp, t_imu)
    acc = np.einsum("nji,nj->ni", st.r, st.a + np.array([0.0, 0.0, GRAVITY]))
    bias = BiasKnots(sp.t_start_ns, 10**9, np.zeros((4, 3)), np.zeros((4, 3)))
    state = State(sp, bias, T_BL, 0.0)
    terms = PlaneTerms(t, x_l, normal, centre, np.full(n, 100.0))
    priors = Priors(se3_from_rt(sp.r[0], sp.p[0]), T_BL, np.zeros(3), np.zeros(3))
    return state, terms, ImuSamples(t_imu, st.omega_b, acc), priors


@pytest.mark.parametrize("calibrate", [False, True])
def test_step_solves_the_damped_normal_equations(calibrate: bool) -> None:
    """The step's right-hand side is minus the gradient of the objective: along any
    direction d, -(H + mu I) step . d equals the derivative of the error."""
    state, terms, imu, priors = _problem_input()
    terms = replace(terms, centre=terms.centre + 0.01)
    problem = Problem(state, terms, imu, priors, load_trajectory_config(), GRAVITY, calibrate)
    values = problem.values()
    gtsam = _libs.gtsam()
    mu = 1e20  # far above the gauge's 1e12, so that step = -gradient / mu
    step = problem.step(values, problem.quadratics(state), mu)
    rng = np.random.default_rng(1)
    for kind in ("all", "poses", "bias", "sensor"):
        d = gtsam.VectorValues()
        slope = 0.0
        for v, key in enumerate(problem.keys):
            sensor = calibrate and v >= len(problem.keys) - 2
            pose = v < state.spline.n_knots
            use = kind == "all" or {"poses": pose, "sensor": sensor}.get(
                kind, not pose and not sensor
            )
            x = rng.normal(size=problem.dim(v)) * float(use)
            d.insert(key, x)
            slope -= mu * float(step.at(key) @ x)
        errs: list[float] = []
        h = 1e-6
        for sign in (1.0, -1.0):
            moved = values.retract(_scaled(d, sign * h))
            errs.append(problem.error(moved, problem.quadratics(problem.state(moved))))
        assert (errs[0] - errs[1]) / (2 * h) == pytest.approx(slope, rel=1e-4, abs=1e-2), kind


def _scaled(d: Any, s: float) -> Any:  # Any: gtsam.VectorValues
    return d.scale(s)


@pytest.mark.parametrize("first_return_s", [0.0, 0.3])
def test_solve_recovers_a_perturbed_trajectory(first_return_s: float) -> None:
    """With frozen true planes the knots return to the truth. With the first returns after
    0.3 s, knot 0 of the 45 deg tilted body is held only by the gauge and smoothness priors,
    which GTSAM's Cholesky calls indeterminate."""
    state, terms, imu, priors = _problem_input(first_return_s=first_return_s)
    sp = state.spline
    rng = np.random.default_rng(2)
    xi = rng.normal(size=(sp.n_knots, 6)) * np.r_[np.full(3, 2e-3), np.full(3, 5e-3)]
    xi[0] = 0.0
    r, p = sp.r.copy(), sp.p.copy()
    for k in range(sp.n_knots):
        m = se3_from_rt(r[k], p[k]) @ se3_exp(xi[k])
        r[k], p[k] = m[:3, :3], m[:3, 3]
    bent = replace(state, spline=Spline(sp.t0_ns, sp.dt_ns, r, p))
    res = solve_inner(bent, terms, imu, priors, load_trajectory_config(), GRAVITY, 10, False)
    assert res.error_after < 1e-2 * res.error_before
    seen = slice(8, sp.n_knots - 2)
    err = np.linalg.norm(res.state.spline.p - sp.p, axis=1)[seen]
    assert err.max() < 1e-3, err.max()
    assert res.max_update_m > 5e-3
