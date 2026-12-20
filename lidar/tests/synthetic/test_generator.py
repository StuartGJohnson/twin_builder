"""Synthetic generator (spec Chapter 12, implementation box "synthetic data")."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from twinlidar.ingest import load_ingest_config, run_ingest
from twinlidar.synthetic import SyntheticConfig, load_synthetic_config, run_synthetic
from twinlidar.synthetic.meshes import Part, box, cylinder, quad
from twinlidar.synthetic.operator import BODY, HANDLE, WORLD
from twinlidar.synthetic.render import make_layer, max_range, nearest_hit
from twinlidar.synthetic.scan import l2_rays, scan_angles, scan_times
from twinlidar.synthetic.scenes import SCENES, build_scene, path_at, path_length
from twinlidar.trajectory import evaluate, load_trajectory

from ..helpers import read_column, read_yaml


def small(duration_s: float = 2.0, **faults: Any) -> SyntheticConfig:  # Any: field values
    cfg = load_synthetic_config()
    return replace(cfg, duration_s=duration_s, faults=replace(cfg.faults, **faults))


def _points(session: Path) -> dict[str, np.ndarray]:
    p = session / "ingest" / "points.parquet"
    return {c: read_column(p, c) for c in ("t_ns", "x", "y", "z", "intensity", "ring")}


# --- scan pattern -----------------------------------------------------------------


def test_l2_rays_follow_eq_l2_geometry() -> None:
    """o + r u equals eq:l2-geometry evaluated directly, for non-zero calibration."""
    sc = replace(
        load_synthetic_config().scan, beta_rad=0.03, xi_rad=-0.02, d_a_m=0.012, d_b_m=-0.008
    )
    rng = np.random.default_rng(0)
    theta = rng.uniform(-np.pi, np.pi, 500)
    alpha = rng.uniform(0.0, np.pi, 500)
    r = rng.uniform(0.3, 20.0, 500)
    o, u = l2_rays(sc, theta, alpha)
    np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1.0, atol=1e-12)
    cb, sb, cx, sx = math.cos(0.03), math.sin(0.03), math.cos(-0.02), math.sin(-0.02)
    a_ = (-cb * sx + sb * cx * np.sin(alpha)) * r + sc.d_b_m
    b_ = np.cos(alpha) * cx * r
    c_ = (sb * sx + cb * cx * np.sin(alpha)) * r
    x = np.c_[
        np.cos(theta) * a_ - np.sin(theta) * b_,
        np.sin(theta) * a_ + np.cos(theta) * b_,
        c_ + sc.d_a_m,
    ]
    np.testing.assert_allclose(o + r[:, None] * u, x, atol=1e-12)


def test_scan_stays_in_field_of_view_and_packets_tile() -> None:
    cfg = load_synthetic_config()
    sc = cfg.scan
    st = scan_times(sc, 1.0, np.random.default_rng(0))
    theta, alpha = scan_angles(sc, st.t_s, st.j)
    _, u = l2_rays(sc, theta, alpha)
    elev = np.degrees(np.arcsin(u[:, 2]))
    assert elev.min() >= -0.8 and elev.max() <= 90.0  # sec:synthetic: measured FoV
    # Packets start every packet_size / rate; increments overshoot by at most the limit.
    period = sc.packet_size / sc.point_rate_hz
    np.testing.assert_allclose(np.diff(st.packet_start_s), period, rtol=1e-9)
    over = st.increment_s * sc.packet_size / period - 1.0
    assert over.min() >= 0.0 and over.max() <= sc.increment_overshoot_max
    # Rate: 64 000 rays per second.
    assert st.t_s.shape[0] == 213 * 300


# --- scenes and returns -----------------------------------------------------------


@pytest.mark.parametrize("name", SCENES)
def test_scenes_build_and_loops_are_clear(name: str) -> None:
    sc = build_scene(name, seed=0)
    assert sum(p.mesh.triangles.shape[0] for p in sc.parts) > 10
    # A 60 s walk at the default speed completes at least one loop (sec:synthetic).
    cfg = load_synthetic_config()
    assert path_length(sc.path_xy) < cfg.motion.speed_m_s * (cfg.duration_s - 3.0)
    xy, _ = path_at(sc.path_xy, np.linspace(0.0, path_length(sc.path_xy), 50))
    np.testing.assert_allclose(xy[0], xy[-1], atol=1e-6)


def test_glass_returns_ten_percent() -> None:
    """A glass pane returns 10% of rays; the rest reach the wall behind it."""
    glass = Part(
        "glass", quad(np.array([[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1.0]])), 0.1, 0.1
    )
    wall = Part("wall", box((3.0, -5.0, -5.0), (3.1, 5.0, 5.0)), 0.7)
    layer = make_layer([glass, wall], [7, 8], lambda t, ow, dw, orr, dr: (ow, dw))
    n = 20000
    rng = np.random.default_rng(1)
    d = np.c_[np.ones(n), rng.uniform(-0.3, 0.3, (n, 2))]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = np.zeros((n, 3))
    dist, label, _, _ = nearest_hit([layer], np.zeros(n), o, d, o, d, rng)
    frac = np.count_nonzero(label == 7) / n
    assert abs(frac - 0.1) < 0.01
    through = label == 8
    np.testing.assert_allclose(dist[through] * d[through, 0], 3.0, atol=1e-3)


def test_max_range_follows_reflectivity() -> None:
    ret = load_synthetic_config().returns
    np.testing.assert_allclose(max_range(ret, np.array([0.1, 0.9, 0.5])), [15.0, 30.0, 22.5])


def test_cylinder_mesh_radius() -> None:
    c = cylinder((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 0.5, 64)
    layer = make_layer([Part("c", c, 0.5)], [0], lambda t, ow, dw, orr, dr: (ow, dw))
    ang = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    d = np.c_[np.cos(ang), np.sin(ang), np.zeros(100)]
    dist, _, _, _ = nearest_hit(
        [layer], np.zeros(100), np.zeros((100, 3)), d, d, d, np.random.default_rng(0)
    )
    assert np.all(dist <= 0.5) and np.all(dist >= 0.5 * math.cos(math.pi / 64) - 1e-6)


# --- generator --------------------------------------------------------------------


def test_deterministic_for_seed(tmp_path: Path) -> None:
    cfg = replace(small(1.5), output=replace(load_synthetic_config().output, bag=False))
    run_synthetic(cfg, tmp_path / "a")
    run_synthetic(cfg, tmp_path / "b")
    run_synthetic(replace(cfg, seed=1), tmp_path / "c")
    a, b, c = _points(tmp_path / "a"), _points(tmp_path / "b"), _points(tmp_path / "c")
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert a["x"].shape != c["x"].shape or not np.array_equal(a["x"], c["x"])
    ia = (tmp_path / "a" / "ingest" / "imu.parquet").read_bytes()
    ib = (tmp_path / "b" / "ingest" / "imu.parquet").read_bytes()
    assert ia == ib


def test_static_start_is_still(tmp_path: Path) -> None:
    cfg = replace(small(2.5), output=replace(load_synthetic_config().output, bag=False))
    run_synthetic(cfg, tmp_path)
    tr = load_trajectory(tmp_path / "truth" / "trajectory.npz")
    t = cfg.t0_ns + np.arange(0, round(cfg.motion.static_start_s * 1e9), 10_000_000)
    st = evaluate(tr.spline, t.astype(np.int64))
    np.testing.assert_allclose(st.omega_b, 0.0, atol=1e-12)
    np.testing.assert_allclose(st.v, 0.0, atol=1e-12)
    later = evaluate(tr.spline, np.array([cfg.t0_ns + 2_400_000_000], dtype=np.int64))
    assert float(np.linalg.norm(later.v)) > 0.1


def test_points_lie_on_truth_with_clock_offset(tmp_path: Path) -> None:
    """Stored points, placed with the truth spline at t + delta (eq:point-world-spline),
    land on the noise-free hit points to within the noise model (eq:point-cov)."""
    cfg = replace(
        small(3.0, clock_offset_s=0.05), output=replace(load_synthetic_config().output, bag=False)
    )
    run_synthetic(cfg, tmp_path)
    tr = load_trajectory(tmp_path / "truth" / "trajectory.npz")
    pts = _points(tmp_path)
    tp = tmp_path / "truth" / "points.parquet"
    xw = np.c_[read_column(tp, "x_world"), read_column(tp, "y_world"), read_column(tp, "z_world")]
    mixed = read_column(tp, "mixed").astype(bool)
    st = evaluate(tr.spline, pts["t_ns"] + tr.delta_lb_ns)
    xl = np.c_[pts["x"], pts["y"], pts["z"]].astype(np.float64)
    q = xl @ tr.t_bl[:3, :3].T + tr.t_bl[:3, 3]
    x = np.einsum("nij,nj->ni", st.r, q) + st.p
    err = np.linalg.norm(x - xw, axis=1)[~mixed]
    r = np.linalg.norm(xl, axis=1)[~mixed]
    bound = 6 * np.hypot(cfg.returns.sigma_r_m, cfg.returns.sigma_perp_rad * r) + 0.002
    assert np.mean(err < bound) > 0.999
    # Without the offset the 50 ms shift is visible on the moving part of the walk.
    st0 = evaluate(tr.spline, pts["t_ns"])
    x0 = np.einsum("nij,nj->ni", st0.r, q) + st0.p
    moving = pts["t_ns"][~mixed] > cfg.t0_ns + 2_000_000_000
    err0 = np.linalg.norm(x0 - xw, axis=1)[~mixed]
    assert np.median(err0[moving]) > 3 * np.median(err[moving])


@pytest.mark.parametrize(("mount", "visible"), [("dome_up", "operator_body"), ("tilted", "handle")])
def test_operator_returns_are_labelled(tmp_path: Path, mount: str, visible: str) -> None:
    """What is visible follows from the mount: dome up sees the head and shoulders,
    tilted (z_L forward and down) sees the handle below the sensor."""
    base = load_synthetic_config()
    cfg = replace(
        small(2.0),
        operator=replace(base.operator, enabled=True),
        rig=replace(base.rig, mount=mount),
        output=replace(base.output, bag=False),
    )
    res = run_synthetic(cfg, tmp_path)
    assert res.label_counts.get(visible, 0) > 1000
    sf = read_column(tmp_path / "ingest" / "points.parquet", "sensor_fixed").astype(bool)
    lab = read_column(tmp_path / "truth" / "points.parquet", "label")
    np.testing.assert_array_equal(sf, lab >= BODY)
    assert set(np.unique(lab)) <= {WORLD, BODY, HANDLE, 4}


def test_ghost_and_gap_in_manifest(tmp_path: Path) -> None:
    cfg = replace(
        small(3.0, ghost=True, ghost_start_s=1.5, ghost_duration_s=0.5, packet_gaps_s=(2.2,)),
        output=replace(load_synthetic_config().output, bag=False),
    )
    run_synthetic(cfg, tmp_path)
    tp = tmp_path / "truth" / "points.parquet"
    t = (read_column(tp, "t_ns") - cfg.t0_ns) * 1e-9
    g = read_column(tp, "ghost").astype(bool)
    assert np.all((t[g] >= 1.5) & (t[g] < 2.0))
    assert np.mean(g[(t >= 1.55) & (t < 1.95)]) == 1.0
    # No returns stamped inside the dropped-packet gap.
    assert not np.any((t > 2.2 + 0.005) & (t < 2.3 - 0.005))
    man = read_yaml(tmp_path / "truth" / "faults.yaml")
    assert man["dropped_packet_gaps_s"] == [[2.2, pytest.approx(2.3)]]
    assert 0.1 <= np.linalg.norm(man["ghost"]["d_pos_m"]) <= 0.5


@pytest.mark.slow
def test_ingesting_bag_reproduces_arrays_exactly(tmp_path: Path) -> None:
    """Implementation box: ingesting the generated bag reproduces the generated arrays.

    Exact (bit for bit) when the bag carries host-clock stamps without transport
    delay, so the clock map is the identity.
    """
    cfg = small(5.0)
    run_synthetic(cfg, tmp_path / "gen")
    run_ingest(tmp_path / "ing", [tmp_path / "gen" / "bag"], load_ingest_config())
    for f, cols in (
        ("points", ("t_ns", "x", "y", "z", "intensity", "ring")),
        ("imu", ("t_ns", "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z")),
        ("clouds", ("stamp_ns", "t_ns", "n_points", "n_backward")),
    ):
        for c in cols:
            a = read_column(tmp_path / "gen" / "ingest" / f"{f}.parquet", c)
            b = read_column(tmp_path / "ing" / "ingest" / f"{f}.parquet", c)
            np.testing.assert_array_equal(a, b, err_msg=f"{f}.{c}")
    meta = read_yaml(tmp_path / "ing" / "ingest" / "meta.yaml")
    assert meta["health_flags"] == ["no_acc_calibration"]


@pytest.mark.slow
def test_ingest_recovers_hardware_clock_and_delays(tmp_path: Path) -> None:
    """With the half-rate hardware clock and transport delays, ingest recovers the
    true times to a few microseconds and everything else exactly."""
    cfg = small(10.0, hardware_clock=True, transport=True, clock_offset_s=0.003)
    run_synthetic(cfg, tmp_path / "gen")
    run_ingest(tmp_path / "ing", [tmp_path / "gen" / "bag"], load_ingest_config())
    for f, cols in (("points", ("x", "y", "z", "intensity")), ("imu", ("gyro_x", "acc_z"))):
        for c in cols:
            a = read_column(tmp_path / "gen" / "ingest" / f"{f}.parquet", c)
            b = read_column(tmp_path / "ing" / "ingest" / f"{f}.parquet", c)
            np.testing.assert_array_equal(a, b, err_msg=f"{f}.{c}")
    for f in ("points", "imu"):
        a = read_column(tmp_path / "gen" / "ingest" / f"{f}.parquet", "t_ns")
        b = read_column(tmp_path / "ing" / "ingest" / f"{f}.parquet", "t_ns")
        # The envelope touches the least-delayed messages (exponential, mean 1 ms):
        # a few microseconds off over 10 s.
        assert np.max(np.abs(a - b)) < 20_000  # ns
        assert np.median(np.abs(a - b)) < 5_000
    meta = read_yaml(tmp_path / "ing" / "ingest" / "meta.yaml")
    assert meta["stamp_source"] == "hardware"
    assert meta["clock"][0]["pieces"][0]["scale"] == pytest.approx(2.0, rel=1e-6)
    assert meta["health_flags"] == ["no_acc_calibration"]
