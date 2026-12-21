"""Global consistency end-to-end tests on synthetic scenes (spec Chapter 6, implementation box).

The initial trajectory is the true one, so that only the error each test injects is
present; the Chapter 5 initialiser has its own end-to-end tests.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from twinlidar.consistency.config import load_consistency_config
from twinlidar.consistency.hypotheses import Hypothesis, candidate_pairs, occupancy
from twinlidar.consistency.registration import Registration
from twinlidar.consistency.segments import Segment
from twinlidar.consistency.stage import (
    ConsistencyInput,
    edge_violation_rate,
    free_space_data,
    generate_hypotheses,
    prepare_segments,
    run_consistency,
    write_outputs,
)
from twinlidar.conventions import se3_from_rt, se3_inverse, se3_log, so3_exp
from twinlidar.init.config import load_init_config
from twinlidar.init.session import load_session
from twinlidar.synthetic import load_synthetic_config, run_synthetic
from twinlidar.trajectory import evaluate, load_trajectory, load_trajectory_config

from ..helpers import read_column, read_yaml

pytestmark = pytest.mark.slow


def _generate(out: Path, scene: str, duration_s: float) -> Path:
    cfg = load_synthetic_config()
    cfg = replace(cfg, scene=scene, duration_s=duration_s, output=replace(cfg.output, bag=False))
    run_synthetic(cfg, out)
    return out


def _truth_input(session: Path) -> ConsistencyInput:
    return ConsistencyInput(
        load_session(session),
        load_trajectory(session / "truth" / "trajectory.npz"),
        np.zeros(0, dtype=np.int64),
    )


def _pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Position (m) and rotation (deg) of a^-1 b."""
    d = se3_log((se3_inverse(a) @ b)[None])[0]
    return float(np.linalg.norm((se3_inverse(a) @ b)[:3, 3])), math.degrees(
        float(np.linalg.norm(d[:3]))
    )


@pytest.fixture(scope="module")
def room30(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 30 s synthetic room walk, shared by the segment-error tests."""
    return _generate(tmp_path_factory.mktemp("room30") / "room", "room", 30.0)


def _move(t_ws: np.ndarray, yaw_deg: float, shift: tuple[float, float, float]) -> np.ndarray:
    """T_WS moved in the world: turned by ``yaw_deg`` about the vertical through its
    origin, then shifted by ``shift`` (m)."""
    d = np.eye(4)
    d[:3, :3] = so3_exp(np.array([[0.0, 0.0, math.radians(yaw_deg)]]))[0]
    c = t_ws[:3, 3]
    d[:3, 3] = c - d[:3, :3] @ c + np.asarray(shift)
    return d @ t_ws


def _suspect_around(plain: ConsistencyInput) -> tuple[ConsistencyInput, int]:
    """The input with both cuts of the middle segment marked suspect, and its index."""
    nominal, _ = prepare_segments(plain, load_consistency_config())
    k = nominal.n // 2
    sus = np.array([nominal.t0_ns[k], nominal.t1_ns[k]], dtype=np.int64)
    return replace(plain, suspect_ns=sus), k


def test_injected_segment_error_is_restored(room30: Path) -> None:
    """Implementation box: a synthetic loop with an injected 0.5 m, 10 deg error in one
    segment; the segment is restored to within 2 cm and 0.5 deg.

    The error is a yaw and a horizontal shift (roll and pitch are observable from gravity
    after initialisation, sec:hypotheses), and the cuts on both sides of the segment are
    suspect, as the initialiser flags such a jump (Chapter 5 implementation box).
    """
    s = room30
    cfg = load_consistency_config()
    tcfg = load_trajectory_config()
    inp, k = _suspect_around(_truth_input(s))
    cuts, segs = prepare_segments(inp, cfg)
    np.testing.assert_array_equal(np.flatnonzero(cuts.suspect_cut), [k - 1, k])

    true_k = segs[k].t_ws
    wrong = _move(true_k, 10.0, (0.3, -0.4, 0.0))
    segs[k] = replace(segs[k], t_ws=wrong)
    pe0, re0 = _pose_error(true_k, wrong)
    assert abs(pe0 - 0.5) < 1e-9 and abs(re0 - 10.0) < 1e-6

    res = run_consistency(inp, cfg, tcfg, prepared=(cuts, segs))

    pe, re = _pose_error(true_k, res.t_ws[k])
    assert pe < 0.02, pe
    assert re < 0.5, re
    for j in range(cuts.n):  # the other segments stay where they were
        pj, rj = _pose_error(res.t_ws0[j] if j != k else true_k, res.t_ws[j])
        assert pj < 0.02 and rj < 0.5, (j, pj, rj)
    # The odometry edges into and out of the shifted segment are the outliers.
    w = res.weights[: cuts.n - 1]
    assert w[k - 1] < 0.5 and w[k] < 0.5
    assert np.all(np.delete(w, [k - 1, k]) > 0.5)
    assert np.all(res.status == 0)

    # The output spline follows the restored segment.
    truth = load_trajectory(s / "truth" / "trajectory.npz").spline
    tq = np.arange(segs[k].t0_ns, segs[k].t1_ns, 50_000_000, dtype=np.int64)
    a, b = evaluate(res.fit.spline, tq), evaluate(truth, tq)
    ta, tb = se3_from_rt(a.r, a.p), se3_from_rt(b.r, b.p)
    errs = [_pose_error(tb[m], ta[m]) for m in range(tq.shape[0])]
    assert max(e[0] for e in errs) < 0.02
    assert max(e[1] for e in errs) < 0.5

    # Artefacts (Appendix A).
    out = write_outputs(s, inp, res, cfg, tcfg, 0.0)
    for f in ("trajectory.npz", "segments.parquet", "graph.npz", "meta.yaml", "provenance.yaml"):
        assert (out / f).is_file(), f
    assert read_column(out / "segments.parquet", "status").tolist() == ["trusted"] * cuts.n
    meta = read_yaml(out / "meta.yaml")
    assert meta["segments"] == cuts.n and meta["suspect_cuts"] == 2
    assert load_trajectory(out / "trajectory.npz").valid.all()


def _wrong(z_true: np.ndarray, t_wsi: np.ndarray, t_wsj: np.ndarray, kind: str) -> np.ndarray:
    """T_SiSj with segment j moved in the world: flipped 180 deg about the vertical through
    its anchor, or shifted 0.3 m across the corridor (world y)."""
    d = np.eye(4)
    if kind == "flip":
        c = t_wsj[:3, 3]
        d[:3, :3] = np.diag([-1.0, -1.0, 1.0])
        d[:3, 3] = c - d[:3, :3] @ c
    else:
        d[1, 3] = 0.3
    out = se3_inverse(t_wsi) @ d @ t_wsj
    pe, re = _pose_error(z_true, out)
    assert (pe > 0.29) if kind != "flip" else (re > 179.0), (pe, re)
    return out


def test_wrong_corridor_hypotheses_are_rejected_by_free_space(tmp_path: Path) -> None:
    """Implementation box: in the corridor, a deliberately wrong hypothesis that is flipped
    by 180 deg or shifted laterally is rejected by free space. Each competes with the
    pair's own hypothesis; the one with the lower violation rate is kept."""
    s = _generate(tmp_path / "corr", "corridor", 16.0)
    cfg = load_consistency_config()
    inp = _truth_input(s)
    cuts, segs = prepare_segments(inp, cfg)
    t_ws = np.stack([g.t_ws for g in segs])
    info = np.diag(np.r_[np.full(3, 1.0 / math.radians(0.5) ** 2), np.full(3, 1.0 / 0.01**2)])
    extra: list[Hypothesis] = []
    for (i, j), kind in (((0, 2), "flip"), ((1, 3), "lateral")):
        z = se3_inverse(t_ws[i]) @ t_ws[j]
        zw = _wrong(z, t_ws[i], t_ws[j], kind)
        reg = Registration(zw, np.eye(6), 1.0, 1000, 1000, 1000, 1.0, 0.01, True, True)
        extra.append(Hypothesis(i, j, zw, info, "injected", reg))

    res = run_consistency(
        inp, cfg, load_trajectory_config(), extra_hypotheses=extra, prepared=(cuts, segs)
    )

    n_odo = cuts.n - 1
    src = [h.source for h in res.hypotheses]
    for h in extra:
        e = n_odo + next(m for m, g in enumerate(res.hypotheses) if g is h)
        assert res.fs_rejected[e], (h.i, h.j)
        assert res.fs_rate[e] > cfg.free_space.max_violation_rate, res.fs_rate[e]
        own = [
            n_odo + m
            for m, g in enumerate(res.hypotheses)
            if g.i == h.i and g.j == h.j and g is not h
        ]
        assert own, f"pair {h.i},{h.j} produced no hypothesis of its own"
        assert any(res.weights[e2] > 0.5 for e2 in own)
        assert all(res.fs_rate[e2] < res.fs_rate[e] for e2 in own)
    assert src.count("injected") == 2
    for j in range(cuts.n):
        pj, rj = _pose_error(t_ws[j], res.t_ws[j])
        assert pj < 0.02 and rj < 0.5, (j, pj, rj)


@pytest.mark.parametrize("scene", ["room", "corridor"])
def test_correct_edges_pass_free_space(tmp_path: Path, scene: str) -> None:
    """Implementation box: correct edges in the room and corridor pass the free-space check
    at the true pose (every overlap candidate pair, both directions)."""
    s = _generate(tmp_path / scene, scene, 20.0)
    cfg = load_consistency_config()
    cuts, segs = prepare_segments(_truth_input(s), cfg)
    t_ws = np.stack([g.t_ws for g in segs])
    fsd = free_space_data(segs, cfg)
    icfg = load_init_config()
    pairs = candidate_pairs(occupancy(segs, t_ws, cfg.overlap.voxel_m), cfg.overlap)
    assert len(pairs) >= cuts.n
    rates = np.array(
        [
            edge_violation_rate(segs, fsd, i, j, se3_inverse(t_ws[i]) @ t_ws[j], cfg, icfg)
            for i, j, _ in pairs
        ]
    )
    verdict = ~np.isnan(rates)  # fewer than 50 reaching rays both ways: no verdict
    assert verdict.mean() > 0.5, verdict.mean()
    bad = [
        p[:2] for p, r in zip(pairs, rates, strict=True) if r > cfg.free_space.max_violation_rate
    ]
    assert not bad, (bad, np.nanmax(rates))


def test_large_yaw_error_is_recovered_by_the_global_search(room30: Path) -> None:
    """Implementation box: the same with a 2 m, 90 deg yaw error, beyond GICP's pull-in
    range, so that the 4-DoF global search must recover it."""
    cfg = load_consistency_config()
    inp, k = _suspect_around(_truth_input(room30))
    cuts, segs = prepare_segments(inp, cfg)
    true_t = np.stack([g.t_ws for g in segs])
    segs[k] = replace(segs[k], t_ws=_move(true_t[k], 90.0, (2.0, 0.0, 0.0)))

    res = run_consistency(inp, cfg, load_trajectory_config(), prepared=(cuts, segs))

    pe, re = _pose_error(true_t[k], res.t_ws[k])
    assert pe < 0.02 and re < 0.5, (pe, re)
    n_odo = cuts.n - 1
    kept = [
        h
        for m, h in enumerate(res.hypotheses)
        if k in (h.i, h.j) and res.weights[n_odo + m] > 0.5 and not res.fs_rejected[n_odo + m]
    ]
    assert kept
    for h in kept:  # every edge that placed segment k came from the global search, correct
        assert h.source in ("global", "widened"), h.source
        assert _pose_error(se3_inverse(true_t[h.i]) @ true_t[h.j], h.z)[0] < 0.05
    assert np.all(res.status == 0)


def _drift_jump(segs: list[Segment], k: int, step_m: float) -> list[Segment]:
    """Segment k moved by ``step_m`` along x and every later segment by twice that: the
    initial trajectory jumped once inside segment k and once after it, so both of k's
    odometry edges disagree with the loop closures that restore its neighbours."""
    out = list(segs)
    for j in range(k, len(segs)):
        m = step_m if j == k else 2.0 * step_m
        out[j] = replace(segs[j], t_ws=_move(segs[j].t_ws, 0.0, (m, 0.0, 0.0)))
    return out


def test_unreliable_segment_is_re_registered(room30: Path) -> None:
    """Implementation box: a segment with a moderate error that its odometry edges reject,
    and no accepted loop edge, is re-registered to its neighbours (Chapter 6, "Bad
    segments and the output trajectory")."""
    cfg = load_consistency_config()
    plain = _truth_input(room30)
    cuts, segs = prepare_segments(plain, cfg)
    k = cuts.n // 2
    true_t = np.stack([g.t_ws for g in segs])
    segs = _drift_jump(segs, k, 0.2)
    hyps, logs = generate_hypotheses(cuts, segs, cfg)
    without_k = [h for h in hyps if k not in (h.i, h.j)]  # k has no loop closure
    assert len(without_k) < len(hyps)

    res = run_consistency(
        plain, cfg, load_trajectory_config(), prepared=(cuts, segs), hypotheses=(without_k, logs)
    )

    limit = math.sqrt(cfg.graph.tls_c2)
    assert res.residual[k - 1] > limit and res.residual[k] > limit
    assert res.status[k] == 1  # re-registered
    assert np.count_nonzero(res.status) == 1
    pe, re = _pose_error(true_t[k], res.t_ws[k])
    assert pe < 0.02 and re < 0.5, (pe, re)


def test_corrupted_segment_is_excluded_and_reported(room30: Path) -> None:
    """Implementation box: a corrupted segment (its returns replaced by noise) is detected
    as unreliable, fails re-registration, and is excluded and reported."""
    cfg = load_consistency_config()
    tcfg = load_trajectory_config()
    plain = _truth_input(room30)
    cuts, segs = prepare_segments(plain, cfg)
    k = cuts.n // 2
    segs = _drift_jump(segs, k, 0.2)
    x = segs[k].x_s
    noise = np.random.default_rng(0).uniform(x.min(axis=0), x.max(axis=0), x.shape)
    segs[k] = replace(segs[k], x_s=noise.astype(np.float32))

    res = run_consistency(plain, cfg, tcfg, prepared=(cuts, segs))

    # Detected as unreliable: nothing ties segment k into the final graph.
    n_odo = cuts.n - 1
    limit = math.sqrt(cfg.graph.tls_c2)
    assert res.residual[k - 1] > limit and res.residual[k] > limit
    for m, h in enumerate(res.hypotheses):
        if k in (h.i, h.j):
            assert res.weights[n_odo + m] < 0.5 or res.fs_rejected[n_odo + m]
    assert res.status[k] == 2  # excluded
    assert np.count_nonzero(res.status) == 1
    out = write_outputs(room30, plain, res, cfg, tcfg, 0.0)
    assert read_yaml(out / "meta.yaml")["excluded_segments"] == [k]
    status = read_column(out / "segments.parquet", "status").tolist()
    assert status[k] == "excluded" and status.count("excluded") == 1
