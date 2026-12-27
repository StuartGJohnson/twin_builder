"""Plane refinement end-to-end on synthetic rooms (spec Chapter 7, implementation box)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from jaxtyping import Bool

from twinlidar.consistency.config import load_consistency_config
from twinlidar.consistency.segments import cut_session
from twinlidar.ingest import load_ingest_config
from twinlidar.init.config import load_init_config
from twinlidar.init.session import load_session
from twinlidar.init.stage import run_init_stage
from twinlidar.plane_refinement.config import load_plane_refinement_config
from twinlidar.plane_refinement.plots import trajectory_error, write_plots
from twinlidar.plane_refinement.refine import (
    DYNAMIC,
    LABELS,
    MISPLACED,
    PLANAR,
    RefinementResult,
    Segments,
    refine_planes,
)
from twinlidar.plane_refinement.stage import RefinementInput, default_noise, write_outputs
from twinlidar.synthetic import load_synthetic_config, run_synthetic
from twinlidar.synthetic.config import FaultsConfig
from twinlidar.trajectory import Trajectory, load_trajectory, load_trajectory_config

from ..helpers import read_column, read_yaml

pytestmark = pytest.mark.slow

DURATION_S = 30.0


def _generate(out: Path, faults: FaultsConfig | None = None) -> Path:
    cfg = load_synthetic_config()
    cfg = replace(
        cfg,
        scene="room",
        duration_s=DURATION_S,
        faults=faults or cfg.faults,
        output=replace(cfg.output, bag=False),
    )
    run_synthetic(cfg, out)
    return out


def _input(session: Path, initial: Trajectory) -> RefinementInput:
    """The session cut into Chapter 6's nominal segments, all trusted."""
    data = load_session(session)
    cuts = cut_session(
        int(data.t_ns[0]),
        int(data.t_ns[-1]) + 1,
        np.zeros(0, dtype=np.int64),
        load_consistency_config().segments,
    )
    return RefinementInput(
        data, initial, Segments(cuts.t0_ns, cuts.t1_ns, np.zeros(cuts.n, dtype=bool))
    )


def _refine(inp: RefinementInput, kappa: float | None = None) -> RefinementResult:
    """The stage on ``inp`` with the default configuration, or with another kappa."""
    cfg = load_plane_refinement_config()
    if kappa is not None:
        cfg = replace(cfg, voxels=replace(cfg.voxels, kappa=kappa))
    return refine_planes(
        inp.data,
        inp.initial,
        inp.segments,
        cfg,
        load_trajectory_config(),
        default_noise(),
    )


def _truth(session: Path) -> Trajectory:
    return load_trajectory(session / "truth" / "trajectory.npz")


def _errors(session: Path, inp: RefinementInput, res: RefinementResult) -> tuple[float, float]:
    """Largest position (m) and rotation (deg) error while returns were recorded."""
    sp, truth = res.state.spline, _truth(session).spline
    t = np.arange(
        max(int(inp.data.t_ns[0]), sp.t_start_ns, truth.t_start_ns),
        min(int(inp.data.t_ns[-1]), sp.t_end_ns, truth.t_end_ns),
        20_000_000,
        dtype=np.int64,
    )
    pos, rot, _ = trajectory_error(sp, truth, t)
    return float(pos.max()), float(rot.max())


def _share(res: RefinementResult, of: Bool[np.ndarray, " N"], label: int) -> float:
    return float(np.count_nonzero(res.label[of] == label) / np.count_nonzero(of))


@pytest.fixture(scope="module")
def room(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, RefinementInput]:
    """A fault-free room with the initialiser's trajectory."""
    s = _generate(tmp_path_factory.mktemp("plane_refinement") / "room")
    run_init_stage(s, load_init_config(), load_trajectory_config(), load_ingest_config())
    return s, _input(s, load_trajectory(s / "init" / "trajectory.npz"))


@pytest.fixture(scope="module")
def refined(room: tuple[Path, RefinementInput]) -> RefinementResult:
    return _refine(room[1])


def _pooled_ratio(res: RefinementResult) -> float:
    """RMS distance of all returns in planes over the noise model's prediction."""
    return float(np.sqrt(res.pmap.cost.sum() / (res.pmap.n - 3).sum()))


@pytest.mark.xfail(
    strict=True,
    reason="spec kappa = 3 accepts voxels with several surfaces as planes (1.17 x noise)",
)
def test_pooled_plane_rms_with_the_spec_kappa(refined: RefinementResult) -> None:
    """Implementation box, over all returns in planes instead of the median voxel. Open
    point for the spec: eq:planarity's kappa."""
    assert abs(_pooled_ratio(refined) - 1.0) < 0.1


def test_pooled_plane_rms_with_a_tighter_kappa(room: tuple[Path, RefinementInput]) -> None:
    """The same with kappa = 1.5: every size converges and the RMS is the noise's."""
    res = _refine(room[1], kappa=1.5)
    assert abs(_pooled_ratio(res) - 1.0) < 0.02
    assert all(res.converged)
    assert _errors(*room, res)[0] < 0.003


def test_room_from_the_initialiser(
    room: tuple[Path, RefinementInput], refined: RefinementResult, tmp_path: Path
) -> None:
    """Implementation box: starting from the initialiser, plane RMS converges to the
    simulated noise within 10% (median voxel) and the trajectory error is below 1 cm."""
    (s, inp), res = room, refined
    tcfg = load_trajectory_config()
    ratio = res.pmap.rms / res.pmap.expected_rms
    assert abs(float(np.median(ratio)) - 1.0) < 0.1
    pos, rot = _errors(s, inp, res)
    assert pos < 0.01, pos
    assert rot < 0.25, rot
    assert not res.misplaced.any()
    assert res.converged[-1]
    everything = np.ones(res.label.shape[0], dtype=bool)
    assert _share(res, everything, PLANAR) > 0.95
    assert _share(res, everything, DYNAMIC) < 0.02  # nothing moves in this scene

    cfg, noise = load_plane_refinement_config(), default_noise()
    out = write_outputs(s, inp, res, cfg, tcfg, noise, 0.0)
    back = load_trajectory(out / "trajectory.npz")
    np.testing.assert_array_equal(back.spline.p, res.state.spline.p)
    np.testing.assert_array_equal(back.t_bl, res.state.t_bl)
    label = read_column(out / "points.parquet", "label")
    assert label.shape[0] == inp.data.t_ns.shape[0]
    np.testing.assert_array_equal(label, np.array(LABELS)[res.label])
    plane = read_column(out / "points.parquet", "plane")
    assert read_column(out / "planes.parquet", "plane").shape[0] == res.pmap.n_leaves
    assert plane.max() == res.pmap.n_leaves - 1 and np.all(plane[label == "planar"] >= 0)
    meta = read_yaml(out / "meta.yaml")
    assert meta["misplaced_segments"] == [] and len(meta["rounds"]) == len(res.rounds)
    assert (out / "provenance.yaml").is_file()

    # Figures, with and without truth.
    truth_file = s / "truth" / "trajectory.npz"
    for d, truth in ((tmp_path / "a", truth_file), (tmp_path / "b", None)):
        for f in write_plots(d, inp, res, cfg, noise, truth):
            assert f.stat().st_size > 10_000, f


def test_ghost_segment_is_flagged(tmp_path: Path) -> None:
    """Implementation box: a ghost segment that passed consistency is found by free space,
    withheld, and does not bend the rest."""
    f = replace(
        load_synthetic_config().faults, ghost=True, ghost_start_s=14.0, ghost_duration_s=2.0
    )
    s = _generate(tmp_path / "ghost", f)
    inp = _input(s, _truth(s))
    res = _refine(inp)

    ghost = read_column(s / "truth" / "points.parquet", "ghost").astype(bool)
    seg = inp.segments.of(inp.data.t_ns)
    expected = np.unique(seg[ghost])
    np.testing.assert_array_equal(np.flatnonzero(res.misplaced), expected)
    assert _share(res, ghost, MISPLACED) == 1.0
    assert _share(res, ~ghost, MISPLACED) < 0.01
    assert _share(res, ~ghost, PLANAR) > 0.95
    pos, _ = _errors(s, inp, res)
    assert pos < 0.01, pos


def test_moving_box_is_labelled_dynamic(tmp_path: Path) -> None:
    """Implementation box: the moving box is labelled dynamic.

    Votes are taken on planar voxels only (sec:fs-votes), so this holds for the box's
    returns in planar voxels. Those that sweep a volume end in non-planar voxels, which
    also stay out of the solve; almost none may survive as static surface.
    """
    s = _generate(tmp_path / "moving", replace(load_synthetic_config().faults, moving_object=True))
    inp = _input(s, _truth(s))
    res = _refine(inp)

    box = read_column(s / "truth" / "points.parquet", "label") == 1
    assert np.count_nonzero(box) > 10_000
    dynamic, planar = _share(res, box, DYNAMIC), _share(res, box, PLANAR)
    assert dynamic / (dynamic + planar) > 0.9, (dynamic, planar)
    assert planar < 0.05, planar
    assert _share(res, ~box, DYNAMIC) < 0.02
    assert not res.misplaced.any()
    pos, _ = _errors(s, inp, res)
    assert pos < 0.01, pos


def test_clock_offset_is_recovered(tmp_path: Path) -> None:
    """Step 4 of the schedule: a 4 ms clock offset that the start ignores is found."""
    s = _generate(tmp_path / "clock", replace(load_synthetic_config().faults, clock_offset_s=4e-3))
    truth = _truth(s)
    assert truth.delta_lb_ns == 4_000_000
    inp = _input(s, replace(truth, delta_lb_ns=0))
    res = _refine(inp)
    assert res.state.delta_lb_s == pytest.approx(4e-3, abs=2e-4)
    assert np.linalg.norm(res.state.t_bl[:3, 3] - truth.t_bl[:3, 3]) < 5e-3
