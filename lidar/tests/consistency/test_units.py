"""Unit tests of the global consistency stage (spec Chapter 6)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from twinlidar.consistency.config import ConsistencyConfig, load_consistency_config
from twinlidar.consistency.freespace import Surfels, surfels, violation_rate
from twinlidar.consistency.global_search import (
    FeatureCloud,
    correspondences,
    fit_4dof,
    gravity_prefilter,
    ransac_4dof,
    search_4dof,
    two_point_solve,
)
from twinlidar.consistency.hypotheses import candidate_pairs
from twinlidar.consistency.pose_graph import Edges, edge_residuals, odometry_edges, solve_graph
from twinlidar.consistency.registration import (
    Registration,
    edge_information,
    evaluate_alignment,
    gicp,
    prepare_cloud,
)
from twinlidar.consistency.segments import Segment, cut_session
from twinlidar.consistency.stage import edge_violation_rate, free_space_data
from twinlidar.conventions import se3_exp, se3_from_rt, se3_inverse, se3_log, so3_exp
from twinlidar.init.config import load_init_config
from twinlidar.init.voxel_map import voxel_keys
from twinlidar.trajectory import load_trajectory_config

S = 1_000_000_000  # ns per second


@pytest.fixture(scope="module")
def cfg() -> ConsistencyConfig:
    return load_consistency_config()


def _exp(xi: list[float]) -> np.ndarray:
    """SE(3) exponential of one [phi; rho] vector."""
    return np.asarray(se3_exp(np.asarray(xi, dtype=np.float64)[None]), dtype=np.float64)[0]


def _rz(psi: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# --- segments (sec:hypotheses, Implementation details) ------------------------------------


def test_cuts_without_suspects_are_nominal(cfg: ConsistencyConfig) -> None:
    c = cut_session(0, 10 * S, np.zeros(0, np.int64), cfg.segments)
    assert c.n == 5
    np.testing.assert_array_equal(c.t0_ns, np.arange(5) * 2 * S)
    np.testing.assert_array_equal(c.t1_ns[-1], 10 * S)
    assert not c.suspect_cut.any()


def test_cuts_take_the_first_suspect_in_range(cfg: ConsistencyConfig) -> None:
    """Greedy rule: from the last cut, the first suspect within [1, 3] s; a suspect less
    than 1 s after a cut is skipped; the last segment stays within [1, 3] s."""
    sus = np.array([2.5, 2.9, 3.2, 9.6], dtype=np.float64)
    c = cut_session(0, int(10.5 * S), (sus * S).astype(np.int64), cfg.segments)
    np.testing.assert_array_equal(c.t1_ns[0], int(2.5 * S))
    assert c.suspect_cut[0]
    assert int(c.t1_ns[1]) == int(4.5 * S) and not c.suspect_cut[1]  # 2.9, 3.2 < 1 s after
    lengths = (c.t1_ns - c.t0_ns) / S
    assert lengths.min() >= 1.0 and lengths.max() <= 3.0
    # 9.6 s would leave 0.9 s: not a cut.
    assert int(9.6 * S) not in c.t1_ns.tolist()
    # Segments next to a suspect cut are untrusted.
    np.testing.assert_array_equal(c.untrusted()[:3], [True, True, False])


def test_short_session_is_one_segment(cfg: ConsistencyConfig) -> None:
    c = cut_session(0, int(0.6 * S), np.zeros(0, np.int64), cfg.segments)
    assert c.n == 1 and int(c.t1_ns[0]) == int(0.6 * S)


# --- odometry edges -----------------------------------------------------------------------


def test_odometry_edges(cfg: ConsistencyConfig) -> None:
    """Z = T_WSj^-1 T_WSj+1, Sigma scaled by Delta T / 2 s and by 100 at a suspect cut."""
    rng = np.random.default_rng(1)
    t_ws = np.stack([_exp(list(rng.normal(0, 0.3, 6))) for _ in range(4)])
    anchor = np.array([1, 3, 4, 6], dtype=np.int64) * S
    suspect = np.array([False, True, False, False])
    e = odometry_edges(t_ws, anchor, suspect, cfg.odometry)
    assert e.n == 3
    np.testing.assert_allclose(e.z[1], se3_inverse(t_ws[1]) @ t_ws[2], atol=1e-12)
    np.testing.assert_allclose(edge_residuals(t_ws, e), 0.0, atol=1e-6)
    var_rot = math.radians(0.2) ** 2
    np.testing.assert_allclose(e.info[0, 0, 0], 1.0 / var_rot)  # Delta T = 2 s
    np.testing.assert_allclose(e.info[2, 3, 3], 1.0 / 0.02**2)  # Delta T = 2 s
    np.testing.assert_allclose(e.info[1, 4, 4], 1.0 / (0.02**2 * 0.5 * 100.0))  # 1 s, suspect
    np.testing.assert_array_equal(e.trusted, [True, False, True])


# --- pose graph (sec:pose-graph) ----------------------------------------------------------


def _loop_graph(noise: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, Edges]:
    """Eight anchors on a circle, odometry plus loop edges between non-neighbours, with
    measurement noise of ``noise`` standard deviations per component."""
    cfg = load_consistency_config()
    n = 8
    truth = np.stack(
        [
            se3_from_rt(
                _rz(2 * math.pi * k / n),
                np.array(
                    [3 * math.cos(2 * math.pi * k / n), 3 * math.sin(2 * math.pi * k / n), 0.0]
                ),
            )
            for k in range(n)
        ]
    )
    anchor = np.arange(n, dtype=np.int64) * 2 * S
    odo = odometry_edges(truth, anchor, np.zeros(n, dtype=bool), cfg.odometry)
    pairs = [(0, 4), (1, 5), (2, 6), (3, 7), (0, 6), (1, 7), (2, 5)]
    info_loop = np.diag(np.r_[np.full(3, 1.0 / math.radians(0.1) ** 2), np.full(3, 1.0 / 0.01**2)])
    loop = Edges(
        np.array([p[0] for p in pairs], dtype=np.int64),
        np.array([p[1] for p in pairs], dtype=np.int64),
        np.stack([se3_inverse(truth[i]) @ truth[j] for i, j in pairs]),
        np.tile(info_loop, (len(pairs), 1, 1)),
        np.zeros(len(pairs), dtype=bool),
        np.zeros(len(pairs), dtype=bool),
        np.arange(len(pairs), dtype=np.int64),
    )
    edges = Edges.concat(odo, loop)
    # Perturb every measurement by `noise` sigma per component.
    z = edges.z.copy()
    for e in range(edges.n):
        sig = 1.0 / np.sqrt(np.diag(edges.info[e]))
        z[e] = z[e] @ _exp(list(rng.normal(0.0, noise, 6) * sig))
    edges = replace(edges, z=z)
    # Initial anchors: truth with a drift.
    init = np.stack([truth[k] @ _exp([0, 0, 0.01 * k, 0.05 * k, 0, 0]) for k in range(n)])
    init[0] = truth[0]
    return truth, init, edges


def test_gnc_equals_least_squares_when_all_edges_are_correct(cfg: ConsistencyConfig) -> None:
    """Implementation box: the graph solution is unchanged when all hypotheses are correct."""
    _, init, edges = _loop_graph(0.5, np.random.default_rng(2))
    pri = load_trajectory_config().priors
    robust = solve_graph(init, edges, cfg.graph, pri)
    plain = solve_graph(init, edges, cfg.graph, pri, robust=False)
    assert robust.inliers().all()
    np.testing.assert_allclose(robust.t_ws, plain.t_ws, atol=1e-6)


def test_gnc_rejects_a_wrong_loop_edge(cfg: ConsistencyConfig) -> None:
    truth, init, edges = _loop_graph(0.3, np.random.default_rng(3))
    z = edges.z.copy()
    bad = edges.n - 1
    z[bad] = z[bad] @ _exp([0.0, 0.0, math.radians(10.0), 0.5, 0.0, 0.0])
    edges = replace(edges, z=z)
    sol = solve_graph(init, edges, cfg.graph, load_trajectory_config().priors)
    assert sol.weights[bad] < 0.5
    assert np.count_nonzero(sol.weights < 0.5) == 1
    err = se3_log(se3_inverse(truth) @ sol.t_ws)
    assert np.abs(err[:, 3:]).max() < 0.01


# --- registration (sec:hypotheses) --------------------------------------------------------


def _box_points(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    faces: tuple[str, ...],
    rng: np.random.Generator,
    n: int,
) -> np.ndarray:
    """Points on the given faces (x-, x+, y-, y+, z-, z+) of an axis-aligned box, 3 mm noise."""
    out: list[np.ndarray] = []
    lo_a, hi_a = np.array(lo), np.array(hi)
    for f in faces:
        axis = "xyz".index(f[0])
        p = rng.uniform(lo_a, hi_a, (n, 3))
        p[:, axis] = lo_a[axis] if f[1] == "-" else hi_a[axis]
        out.append(p)
    pts = np.concatenate(out)
    return pts + rng.normal(0.0, 0.003, pts.shape)


def _cloud_pair(
    faces: tuple[str, ...], t_ts: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lo, hi = (-3.0, -1.0, 0.0), (3.0, 1.0, 2.5)
    x_t = _box_points(lo, hi, faces, rng, 6000)
    x_w = _box_points(lo, hi, faces, rng, 6000)  # independently sampled source
    x_s = (x_w - t_ts[:3, 3]) @ t_ts[:3, :3]  # T_ts^-1 x
    return x_t, x_s


def test_gicp_recovers_a_room_pose_and_passes_acceptance(cfg: ConsistencyConfig) -> None:
    rc = cfg.registration
    t_ts = se3_from_rt(so3_exp(np.array([[0.02, -0.01, 0.4]]))[0], np.array([0.3, -0.2, 0.05]))
    x_t, x_s = _cloud_pair(("x-", "x+", "y-", "y+", "z-", "z+"), t_ts, 4)
    tgt = prepare_cloud(x_t, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 0)
    src = prepare_cloud(x_s, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 0)
    init = t_ts @ _exp([0.02, 0.0, -0.03, 0.08, -0.06, 0.04])
    reg = gicp(tgt, src, init, rc)
    err = se3_log((se3_inverse(t_ts) @ reg.t_ts)[None])[0]
    assert np.degrees(np.linalg.norm(err[:3])) < 0.1
    assert np.linalg.norm(err[3:]) < 0.005
    assert reg.accepted and reg.inlier_fraction > 0.9 and reg.rms_m < 0.01
    info = edge_information(reg, rc)
    np.testing.assert_allclose(info, info.T)
    assert np.linalg.eigvalsh(info).min() > 0.0


def test_gicp_hessian_uses_the_gtsam_right_perturbation(cfg: ConsistencyConfig) -> None:
    """In a corridor (no end walls) the weakest direction of the GICP Hessian is the
    translation along the corridor axis. With GTSAM's right perturbation
    T_ts Exp([phi; rho]) that axis appears in the source frame, R_ts^T e_x; a left
    perturbation would give e_x itself."""
    rc = cfg.registration
    t_ts = se3_from_rt(so3_exp(np.array([[0.1, 0.0, math.pi / 2]]))[0], np.array([0.5, 0.2, 0.0]))
    x_t, x_s = _cloud_pair(("y-", "y+", "z-", "z+"), t_ts, 5)
    tgt = prepare_cloud(x_t, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 0)
    src = prepare_cloud(x_s, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 0)
    reg = gicp(tgt, src, t_ts, rc)
    w, v = np.linalg.eigh(0.5 * (reg.hessian + reg.hessian.T))
    weak = v[:, 0]
    assert np.linalg.norm(weak[:3]) < 0.05  # pure translation
    axis_source = t_ts[:3, :3].T @ np.array([1.0, 0.0, 0.0])
    assert abs(float(weak[3:] @ axis_source)) > 0.99
    assert abs(float(weak[3])) < 0.2  # not the target-frame x axis
    assert w[0] < 0.05 * w[1]  # measured 0.013: plane edges carry a little axial information


def test_edge_information_scaling(cfg: ConsistencyConfig) -> None:
    """Omega = kappa_info (3n / 2E) H (sec:hypotheses)."""
    h = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    reg = Registration(np.eye(4), h, 50.0, 1000, 0, 0, 0.0, 0.0, 0.0, 0.0, True, True)
    info = edge_information(reg, cfg.registration)
    np.testing.assert_allclose(info, cfg.registration.info_scale * (3000.0 / 100.0) * h)
    assert cfg.registration.info_scale == 0.03


# --- overlap candidates -------------------------------------------------------------------


def test_candidate_pairs(cfg: ConsistencyConfig) -> None:
    def occ(x0: float) -> np.ndarray:
        g = np.stack(np.meshgrid(np.arange(8), np.arange(8), [0], indexing="ij"), -1)
        pts = (g.reshape(-1, 3) + 0.5) * 0.5 + np.array([x0, 0.0, 0.0])
        return np.unique(voxel_keys(pts, 0.5))

    # 0, 1, 2 coincide; 3 is 4.6 m away (0.6 m gap: only the 1 m margin joins it);
    # 4 is 20 m away.
    o = [occ(0.0), occ(0.0), occ(0.0), occ(4.6), occ(20.0)]
    pairs = {(i, j) for i, j, _ in candidate_pairs(o, cfg.overlap)}
    assert (0, 2) in pairs
    assert (0, 1) not in pairs and (1, 2) not in pairs  # neighbours are odometry edges
    assert (1, 3) in pairs  # via the expanded footprints
    assert not any(4 in p for p in pairs)


# --- gravity-aware 4-DoF search (eq:4dof) -------------------------------------------------


def test_two_point_solver_is_exact() -> None:
    rng = np.random.default_rng(6)
    psi = rng.uniform(-math.pi, math.pi, 50)
    t = rng.normal(0.0, 3.0, (50, 3))
    p_k, p_l = rng.normal(0.0, 4.0, (50, 3)), rng.normal(0.0, 4.0, (50, 3))
    rot = np.stack([_rz(a) for a in psi])
    q_k = np.einsum("bij,bj->bi", rot, p_k) + t
    q_l = np.einsum("bij,bj->bi", rot, p_l) + t
    psi_e, t_e = two_point_solve(p_k, p_l, q_k, q_l)
    np.testing.assert_allclose(np.angle(np.exp(1j * (psi_e - psi))), 0.0, atol=1e-9)
    np.testing.assert_allclose(t_e, t, atol=1e-9)


def test_fit_4dof_least_squares() -> None:
    rng = np.random.default_rng(7)
    p = rng.normal(0.0, 3.0, (400, 3))
    q = p @ _rz(2.0).T + np.array([1.0, -2.0, 0.3]) + rng.normal(0.0, 0.01, p.shape)
    psi, t = fit_4dof(p, q)
    assert abs(psi - 2.0) < 1e-3
    np.testing.assert_allclose(t, [1.0, -2.0, 0.3], atol=5e-3)


def _matches(rng: np.random.Generator, n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    p = rng.uniform([-5, -5, 0], [5, 5, 3], (n_in + n_out, 3))
    q = p @ _rz(-1.2).T + np.array([2.0, 0.5, -0.1])
    q[:n_in] += rng.normal(0.0, 0.03, (n_in, 3))
    q[n_in:] = rng.uniform([-5, -5, 0], [5, 5, 3], (n_out, 3))  # wrong matches
    return p, q


def test_ransac_4dof_with_ten_percent_inliers(cfg: ConsistencyConfig) -> None:
    rng = np.random.default_rng(8)
    p, q = _matches(rng, 60, 540)
    sols = ransac_4dof(p, q, cfg.global_search, cfg.global_search.max_draws, rng)
    assert 1 <= len(sols) <= cfg.global_search.keep
    best = sols[0]
    assert abs(best.psi + 1.2) < math.radians(1.0)
    np.testing.assert_allclose(best.t, [2.0, 0.5, -0.1], atol=0.05)
    assert best.inliers >= 55


def test_gravity_prefilter_keeps_consistent_pairs(cfg: ConsistencyConfig) -> None:
    rng = np.random.default_rng(9)
    p, q = _matches(rng, 150, 150)
    keep = gravity_prefilter(p, q, cfg.global_search.tau_z_m, cfg.global_search.tau_d_m)
    assert keep[:150].mean() > 0.95
    assert keep[150:].mean() < 0.05


def test_correspondences_are_mutual() -> None:
    rng = np.random.default_rng(10)
    f = rng.normal(0.0, 1.0, (40, 33))
    perm = rng.permutation(40)
    src = FeatureCloud(rng.normal(0.0, 1.0, (40, 3)), f)
    dst = FeatureCloud(rng.normal(0.0, 1.0, (40, 3)), f[perm] + rng.normal(0.0, 1e-3, (40, 33)))
    i, j = correspondences(src, dst)
    assert i.shape[0] == 40
    np.testing.assert_array_equal(perm[j], i)


def test_global_search_gives_nothing_below_ten_prefiltered_pairs(cfg: ConsistencyConfig) -> None:
    """Fewer than 10 pairs surviving the pre-filter: the matches are treated as noise and
    the search returns no solution (sec:hypotheses)."""
    gc = cfg.global_search
    assert gc.min_prefilter_pairs == 10

    def pair(n: int) -> tuple[FeatureCloud, FeatureCloud]:
        rng = np.random.default_rng(11)
        p = rng.uniform([-5, -5, 0], [5, 5, 3], (n, 3))
        q = p @ _rz(0.7).T + np.array([1.0, -2.0, 0.0])
        f = rng.normal(0.0, 1.0, (n, 33))  # identical features: n exact mutual matches
        return FeatureCloud(p, f), FeatureCloud(q, f.copy())

    assert search_4dof(*pair(9), gc, np.random.default_rng(0)) == []
    sols = search_4dof(*pair(10), gc, np.random.default_rng(0))
    assert sols and abs(sols[0].psi - 0.7) < math.radians(0.5)


def test_acceptance_is_two_way_against_a_noise_target(cfg: ConsistencyConfig) -> None:
    """A room registered onto space-filling noise passes the one-way test (every source
    point has a close neighbour) but not the reverse one (sec:hypotheses)."""
    rc = cfg.registration
    rng = np.random.default_rng(12)
    lo, hi = (-3.0, -2.0, 0.0), (3.0, 2.0, 2.5)
    room = _box_points(lo, hi, ("x-", "x+", "y-", "y+", "z-", "z+"), rng, 6000)
    noise = rng.uniform(lo, hi, (room.shape[0], 3))
    tgt = prepare_cloud(noise, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 0)
    src = prepare_cloud(room, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 0)
    n_ov, n_in, rms = evaluate_alignment(tgt, src, np.eye(4), rc)
    assert n_in / n_ov > rc.min_inlier_fraction and rms < rc.max_rms_m  # one way: passes
    reg = gicp(tgt, src, np.eye(4), rc)
    assert reg.inlier_fraction > rc.min_inlier_fraction and reg.rms_m < rc.max_rms_m
    assert not (reg.inlier_fraction_rev > rc.min_inlier_fraction and reg.rms_rev_m < rc.max_rms_m)
    assert not reg.accepted
    assert gicp(src, src, np.eye(4), rc).accepted  # the room onto itself still passes


# --- free space (sec:fs-verification, eq:fs-violation) ------------------------------------


def _floor(z: float = 0.05, half: float = 3.0) -> np.ndarray:
    """A dense plane at height z (mid-voxel), 2 cm grid."""
    g = np.arange(-half, half, 0.02) + 0.01
    xx, yy = np.meshgrid(g, g, indexing="ij")
    return np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, z)]


def _rays_to(o: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.broadcast_to(o, targets.shape).copy(), targets


def test_surfels_need_a_planar_extent(cfg: ConsistencyConfig) -> None:
    fs = cfg.free_space
    s = surfels(_floor(half=0.5), fs)
    assert s.n == 100
    np.testing.assert_allclose(np.abs(s.normal[:, 2]), 1.0, atol=1e-6)
    line = np.c_[np.linspace(0.01, 0.99, 200), np.full(200, 0.05), np.full(200, 0.05)]
    assert surfels(line, fs).n == 0  # one scan line: normal undetermined


@pytest.fixture(scope="module")
def floor_surfels(cfg: ConsistencyConfig) -> Surfels:
    return surfels(_floor(), cfg.free_space)


def _rate(
    o: np.ndarray, x: np.ndarray, surf: Surfels, cfg: ConsistencyConfig
) -> tuple[float, int, int]:
    w = load_init_config().window
    return violation_rate(o, x, surf, cfg.free_space, w.sigma_r_m, w.sigma_perp_rad)


def _ground_points(n: int, radius: float, z: float, rng: np.random.Generator) -> np.ndarray:
    a = rng.uniform(0.0, 2.0 * math.pi, n)
    r = rng.uniform(0.0, radius, n)
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]


def test_rays_ending_on_the_surface_do_not_violate(
    cfg: ConsistencyConfig, floor_surfels: Surfels
) -> None:
    rng = np.random.default_rng(11)
    o, x = _rays_to(np.array([0.0, 0.0, 1.5]), _ground_points(300, 2.0, 0.05, rng))
    rate, n_viol, n_reach = _rate(o, x, floor_surfels, cfg)
    assert n_reach > 250 and n_viol == 0 and rate == 0.0


def test_rays_through_the_surface_violate(cfg: ConsistencyConfig, floor_surfels: Surfels) -> None:
    rng = np.random.default_rng(12)
    o, x = _rays_to(np.array([0.0, 0.0, 1.5]), _ground_points(300, 2.0, -0.5, rng))
    rate, _, n_reach = _rate(o, x, floor_surfels, cfg)
    assert n_reach > 250 and rate > 0.95


def test_margin_is_a_depth_behind_the_plane(cfg: ConsistencyConfig, floor_surfels: Surfels) -> None:
    """eq:fs-violation: at 70 deg incidence a return 3 cm behind the floor is 8.8 cm past it
    along the ray; it is within the 5 cm margin. 10 cm behind is a violation."""
    o = np.array([[0.0, 0.0, 1.0]])
    u = np.array([math.sin(math.radians(70.0)), 0.0, -math.cos(math.radians(70.0))])
    s_floor = 0.95 / math.cos(math.radians(70.0))  # down to z = 0.05
    for depth, violates in ((0.03, False), (0.10, True)):
        x = o + u * (s_floor + depth / math.cos(math.radians(70.0)))
        rate, _, n_reach = _rate(o, x, floor_surfels, cfg)
        assert n_reach == 1
        assert (rate == 1.0) is violates, depth


def test_long_and_grazing_rays_are_not_counted(
    cfg: ConsistencyConfig, floor_surfels: Surfels
) -> None:
    """Only rays up to r_fs = 8 m and crossings with incidence below 80 deg count."""
    # 9 m ray straight through the floor.
    rate, n_viol, n_reach = _rate(
        np.array([[0.0, 0.0, 8.5]]), np.array([[0.0, 0.0, -0.5]]), floor_surfels, cfg
    )
    assert (rate, n_viol, n_reach) == (0.0, 0, 0)
    # 85 deg incidence, 1 m behind the floor along the normal: not counted.
    o = np.array([[-2.5, 0.0, 0.3]])
    u = np.array([math.sin(math.radians(85.0)), 0.0, -math.cos(math.radians(85.0))])
    x = o + u * ((0.25 + 0.2) / math.cos(math.radians(85.0)))
    assert float(np.linalg.norm(x - o)) < 8.0
    assert _rate(o, x, floor_surfels, cfg)[2] == 0


def test_fewer_than_50_reaching_rays_give_no_verdict(cfg: ConsistencyConfig) -> None:
    """sec:fs-verification: a direction with fewer than 50 rays reaching the other
    segment's surfels gives no verdict; with neither direction, the edge rate is NaN."""
    rng = np.random.default_rng(13)
    floor = _floor()
    seg_b = Segment(
        1,
        0,
        1,
        0,
        np.eye(4),
        np.zeros(int(floor.shape[0]), dtype=np.int64),
        floor.astype(np.float32),
        np.tile([0.0, 0.0, 1.5], (floor.shape[0], 1)).astype(np.float32),
    )
    icfg = load_init_config()
    for n_rays, verdict in ((30, False), (300, True)):
        below = _ground_points(n_rays, 2.5, -0.5, rng)
        below[:, :2] = np.round(below[:, :2] / 0.1) * 0.1 + 0.05  # one return per 0.1 m cell
        below = np.unique(below, axis=0)
        seg_a = Segment(
            0,
            0,
            1,
            0,
            np.eye(4),
            np.zeros(int(below.shape[0]), dtype=np.int64),
            below.astype(np.float32),
            np.tile([0.0, 0.0, 1.5], (below.shape[0], 1)).astype(np.float32),
        )
        segs = [seg_a, seg_b]
        rate = edge_violation_rate(segs, free_space_data(segs, cfg), 0, 1, np.eye(4), cfg, icfg)
        if verdict:
            assert below.shape[0] >= 50 and rate > 0.95
        else:
            assert math.isnan(rate)


def test_gicp_cloud_is_capped_by_seeded_subsampling(cfg: ConsistencyConfig) -> None:
    """GICP clouds are subsampled to at most 20 000 points after the 0.1 m downsampling,
    deterministically for a given seed (sec:hypotheses); smaller clouds are untouched."""
    rc = cfg.registration
    assert rc.gicp_max_points == 20000
    rng = np.random.default_rng(13)
    vol = rng.uniform((-3.0, -2.0, 0.0), (3.0, 2.0, 2.5), (200000, 3))  # ~60 000 voxels
    a = prepare_cloud(vol, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 0)
    b = prepare_cloud(vol, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 0)
    c = prepare_cloud(vol, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 1)
    assert a.size == rc.gicp_max_points
    np.testing.assert_array_equal(a.points, b.points)
    assert not np.array_equal(a.points, c.points)
    room = _box_points((-3.0, -2.0, 0.0), (3.0, 2.0, 2.5), ("x-", "y-", "z-"), rng, 3000)
    full = prepare_cloud(room, rc.local_voxel_m, rc.gicp_neighbours, 0.5, 10**9, 0)
    capped = prepare_cloud(room, rc.local_voxel_m, rc.gicp_neighbours, 0.5, rc.gicp_max_points, 0)
    assert full.size < rc.gicp_max_points
    np.testing.assert_array_equal(capped.points, full.points)
