"""Initialiser end-to-end tests on synthetic scenes (spec Chapter 5, implementation box)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from twinlidar.cli import main
from twinlidar.conventions import GRAVITY, se3_from_rt, se3_inverse, so3_log
from twinlidar.ingest import load_ingest_config, run_ingest
from twinlidar.init.body_pass2 import ChunkMask, load_chunk_mask, second_pass
from twinlidar.init.config import load_init_config
from twinlidar.init.odometry import Odometry, OdometryResult, SessionData, suspect_flags
from twinlidar.init.session import load_session
from twinlidar.init.stage import run_initialisation
from twinlidar.synthetic import load_synthetic_config, run_synthetic
from twinlidar.trajectory import Spline, evaluate, load_trajectory, load_trajectory_config

from ..helpers import read_column, read_yaml

pytestmark = pytest.mark.slow


def _generate(out: Path, scene: str, duration_s: float, **faults: Any) -> Path:  # Any: field values
    cfg = load_synthetic_config()
    cfg = replace(
        cfg,
        scene=scene,
        duration_s=duration_s,
        faults=replace(cfg.faults, **faults),
        output=replace(cfg.output, bag=False),
    )
    run_synthetic(cfg, out)
    return out


def _errors(est: Spline, truth: Spline, t_end_ns: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position (m) and rotation (deg) errors every 50 ms after aligning the first pose
    (the gauge: position and yaw are fixed by the static start, sec:static-start)."""
    tq = np.arange(est.t_start_ns, min(est.t_end_ns, truth.t_end_ns, t_end_ns), 50_000_000)
    tq = tq.astype(np.int64)
    a, b = evaluate(est, tq), evaluate(truth, tq)
    ta, tb = se3_from_rt(a.r, a.p), se3_from_rt(b.r, b.p)
    tb = (ta[0] @ se3_inverse(tb[0])) @ tb
    pe = np.linalg.norm(ta[:, :3, 3] - tb[:, :3, 3], axis=1)
    re = np.degrees(
        np.linalg.norm(so3_log(np.swapaxes(ta[:, :3, :3], 1, 2) @ tb[:, :3, :3]), axis=1)
    )
    return tq, pe, re


def _odometry(session: Path) -> OdometryResult:
    data = load_session(session)
    return Odometry(data, load_init_config(), load_trajectory_config(), GRAVITY).run()


def test_room_60s_stage_meets_accuracy(tmp_path: Path) -> None:
    """Implementation box: room 60 s, error < 5 cm and < 1 deg; the stage writes its files."""
    s = _generate(tmp_path / "room", "room", 60.0)
    assert main(["--skip-env-check", "init", str(s)]) == 0
    out = s / "init"
    for f in (
        "trajectory.npz",
        "windows.parquet",
        "map.npz",
        "body_mask.npz",
        "meta.yaml",
        "provenance.yaml",
    ):
        assert (out / f).is_file(), f
    tr = load_trajectory(out / "trajectory.npz")
    truth = load_trajectory(s / "truth" / "trajectory.npz")
    t_last = int(read_column(s / "ingest" / "points.parquet", "t_ns")[-1])
    _, pe, re = _errors(tr.spline, truth.spline, t_last)
    assert pe.max() < 0.05, pe.max()
    assert re.max() < 1.0, re.max()
    assert tr.valid.all()
    meta = read_yaml(out / "meta.yaml")
    assert meta["suspect_windows"] == 0
    assert meta["steps"] == read_column(out / "windows.parquet", "step").shape[0]


def test_corridor_raises_degeneracy_flag(tmp_path: Path) -> None:
    """Implementation box: the corridor raises the degeneracy flag, and with the static
    biases anchoring the solve the trajectory stays accurate (< 5 cm, < 1 deg)."""
    s = _generate(tmp_path / "corr", "corridor", 12.0)
    res = _odometry(s)
    q = load_init_config().quality
    ratio, suspect = suspect_flags(res.records, q)
    assert np.any(ratio < q.min_degeneracy_ratio)
    assert np.any(suspect)
    truth = load_trajectory(s / "truth" / "trajectory.npz")
    t_last = int(read_column(s / "ingest" / "points.parquet", "t_ns")[-1])
    _, pe, re = _errors(res.store.spline(), truth.spline, t_last)
    assert pe.max() < 0.05, pe.max()
    assert re.max() < 1.0, re.max()


def test_injected_jump_is_flagged_suspect(tmp_path: Path) -> None:
    """Implementation box: a 0.2 m jump (ghost fault, 0.2 m in a seeded random direction,
    no rotation) is flagged at its start and end, and no window away from it is flagged."""
    start, dur = 6.0, 2.0
    s = _generate(
        tmp_path / "ghost",
        "room",
        12.0,
        ghost=True,
        ghost_start_s=start,
        ghost_duration_s=dur,
        ghost_offset_m=(0.2, 0.2),
        ghost_rotation_deg=(0.0, 0.0),
    )
    res = _odometry(s)
    _, suspect = suspect_flags(res.records, load_init_config().quality)
    t0 = int(load_session(s).t_first_ns)
    t1 = np.array([(r.t1_ns - t0) * 1e-9 for r in res.records])
    w0 = np.array([(r.t0_ns - t0) * 1e-9 for r in res.records])

    # Window i covers [w0, t1]; flagged windows are those whose new interval meets an edge.
    def near(e: float) -> np.ndarray:
        return (w0 <= e + 0.3) & (t1 >= e)

    assert np.any(suspect & near(start)), "jump into the ghost not flagged"
    assert np.any(suspect & near(start + dur)), "jump out of the ghost not flagged"
    assert not np.any(suspect & (t1 < start)), "suspect before the ghost"
    assert not np.any(suspect & (w0 > start + dur + 1.0)), "suspect after the ghost"


@dataclass(frozen=True)
class _Operator:
    """Corridor walk with the operator, ingested from its bag, ingest mask emptied."""

    gen: Path
    data: SessionData  # usable everywhere: the emptied mask labels nothing
    blank: ChunkMask
    truth: np.ndarray  # true sensor-fixed label of each return in view


@pytest.fixture(scope="module")
def operator_session(tmp_path_factory: pytest.TempPathFactory) -> _Operator:
    """sec:eval-body: the ingest mask labels 98.5% of the operator in this walk with its
    misses spread evenly in time, so the second pass is tested with it emptied."""
    root = tmp_path_factory.mktemp("operator")
    gen = root / "gen"
    cfg = load_synthetic_config()
    cfg = replace(  # the operator is off by default
        cfg, scene="corridor", duration_s=20.0, operator=replace(cfg.operator, enabled=True)
    )
    run_synthetic(cfg, gen)
    run_ingest(root / "ing", [gen / "bag"], load_ingest_config())
    truth = read_column(gen / "ingest" / "points.parquet", "sensor_fixed").astype(bool)
    ingest = load_chunk_mask(root / "ing" / "ingest" / "body_mask.npz")
    blank = ChunkMask(
        ingest.chunk_t0_ns,
        ingest.chunk_t1_ns,
        ingest.chunk_inherited,
        np.zeros(ingest.n_chunks + 1, dtype=np.int64),
        np.zeros(0, dtype=np.int32),
        ingest.grid,
    )
    data = load_session(root / "ing")
    data = replace(data, usable=~blank.point_flags(data.t_ns, data.x_l))
    assert data.usable.all()
    assert np.array_equal(read_column(gen / "ingest" / "points.parquet", "t_ns"), data.t_ns)
    return _Operator(gen, data, blank, truth)


def _recall_and_false_positives(flags: np.ndarray, truth: np.ndarray) -> tuple[float, int]:
    recall = float(np.count_nonzero(flags & truth)) / float(np.count_nonzero(truth))
    return recall, int(np.count_nonzero(flags & ~truth))


def test_second_pass_alone_with_true_trajectory(operator_session: _Operator) -> None:
    """sec:eval-body: with the ingest mask emptied and the true trajectory, the second
    pass alone recovers >= 90% of the operator returns in view, with at most one false
    positive per 1e5 world returns."""
    op = operator_session
    cfg = load_init_config().body_pass2
    truth_spline = load_trajectory(op.gen / "truth" / "trajectory.npz").spline
    r = second_pass(op.data, truth_spline, op.blank, cfg, round(cfg.ray_sweep_s * 1e9))
    recall, false_pos = _recall_and_false_positives(
        r.mask.point_flags(op.data.t_ns, op.data.x_l), op.truth
    )
    assert recall >= 0.90, recall
    assert false_pos <= 1e-5 * np.count_nonzero(~op.truth), false_pos


def test_second_pass_alone_with_initial_trajectory(operator_session: _Operator) -> None:
    """sec:eval-body: as above with the initialiser's own trajectory, >= 85%; the mask
    change triggers the re-run (sec:body-pass2)."""
    op = operator_session
    res = run_initialisation(op.data, load_init_config(), load_trajectory_config(), op.blank)
    assert res.pass2 is not None
    recall, false_pos = _recall_and_false_positives(
        res.pass2.mask.point_flags(op.data.t_ns, op.data.x_l), op.truth
    )
    assert recall >= 0.85, recall
    assert false_pos <= 1e-5 * np.count_nonzero(~op.truth), false_pos
    assert res.reruns >= 1
