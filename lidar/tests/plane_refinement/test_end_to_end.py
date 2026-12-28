"""Plane refinement end-to-end on synthetic rooms (spec Chapter 7, implementation box)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from jaxtyping import Bool, Float64

from twinlidar.consistency.config import load_consistency_config
from twinlidar.consistency.segments import cut_session
from twinlidar.consistency.stage import run_consistency_stage
from twinlidar.conventions import so3_exp
from twinlidar.evaluation.trajectory import rotation_split, trajectory_error
from twinlidar.ingest import load_ingest_config
from twinlidar.init.config import load_init_config
from twinlidar.init.session import load_session
from twinlidar.init.stage import run_init_stage
from twinlidar.plane_refinement.config import load_plane_refinement_config
from twinlidar.plane_refinement.plots import surface_error, write_plots
from twinlidar.plane_refinement.refine import (
    DYNAMIC,
    LABELS,
    MISPLACED,
    PLANAR,
    RefinementResult,
    Segments,
    refine_planes,
)
from twinlidar.plane_refinement.solver import Free
from twinlidar.plane_refinement.stage import RefinementInput, default_noise, write_outputs
from twinlidar.synthetic import load_synthetic_config, run_synthetic
from twinlidar.synthetic.config import FaultsConfig
from twinlidar.trajectory import Trajectory, load_trajectory, load_trajectory_config
from twinlidar.trajectory.spline import Spline

from ..helpers import read_column, read_yaml

pytestmark = pytest.mark.slow

DURATION_S = 30.0


def _generate(out: Path, faults: FaultsConfig | None = None, scene: str = "room") -> Path:
    cfg = load_synthetic_config()
    cfg = replace(
        cfg,
        scene=scene,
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


def _refine(inp: RefinementInput) -> RefinementResult:
    """The stage on ``inp`` with the default configuration."""
    return refine_planes(
        inp.data,
        inp.initial,
        inp.segments,
        load_plane_refinement_config(),
        load_trajectory_config(),
        default_noise(),
    )


def _truth(session: Path) -> Trajectory:
    return load_trajectory(session / "truth" / "trajectory.npz")


@dataclass(frozen=True)
class Errors:
    """Trajectory error while returns were recorded (sec:eval-gt): m and deg."""

    pos_max: float
    rot_max: float
    pos_rms: float
    shape_rms: float
    tilt: float


def _errors(session: Path, inp: RefinementInput, sp: Spline) -> Errors:
    truth = _truth(session).spline
    t = np.arange(
        max(int(inp.data.t_ns[0]), sp.t_start_ns, truth.t_start_ns),
        min(int(inp.data.t_ns[-1]), sp.t_end_ns, truth.t_end_ns),
        20_000_000,
        dtype=np.int64,
    )
    pos, rot, _ = trajectory_error(sp, truth, t)
    split = rotation_split(sp, truth, t)
    return Errors(
        float(pos.max()),
        float(rot.max()),
        float(np.sqrt(np.mean(pos**2))),
        split.shape_rms_deg,
        split.tilt_deg,
    )


def _share(res: RefinementResult, of: Bool[np.ndarray, " N"], label: int) -> float:
    return float(np.count_nonzero(res.label[of] == label) / np.count_nonzero(of))


@dataclass(frozen=True)
class Case:
    """A session refined from the trajectory of an earlier stage."""

    session: Path
    inp: RefinementInput
    res: RefinementResult

    @property
    def before(self) -> Errors:
        return _errors(self.session, self.inp, self.inp.initial.spline)

    @property
    def after(self) -> Errors:
        return _errors(self.session, self.inp, self.res.state.spline)

    @property
    def box(self) -> Bool[np.ndarray, " N"]:
        """Returns of the moving box."""
        return read_column(self.session / "truth" / "points.parquet", "label") == 1


class Pipeline:
    """Rooms run through the earlier stages, each made once per test module.

    ``scene`` is "room" or "box" (the same room with a box crossing it); ``start`` is the
    stage whose trajectory refinement starts from, "init" (Chapter 5) or "consistency"
    (Chapter 6), or "degraded": Chapter 6 plus the error of :func:`_degrade`.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        self._cases: dict[tuple[str, str], Case] = {}

    def trajectory(self, scene: str, start: str) -> tuple[Path, Trajectory]:
        s = self._root / scene
        if not s.exists():
            faults = load_synthetic_config().faults
            _generate(s, replace(faults, moving_object=scene == "box"))
            run_init_stage(s, load_init_config(), load_trajectory_config(), load_ingest_config())
        if start == "consistency" and not (s / start).exists():
            run_consistency_stage(s, load_consistency_config(), load_trajectory_config())
        return s, load_trajectory(s / start / "trajectory.npz")

    def case(self, scene: str, start: str) -> Case:
        if (scene, start) not in self._cases:
            if start == "degraded":
                s, tr = self.trajectory(scene, "consistency")
                inp = _degrade(s, tr)
            else:
                s, tr = self.trajectory(scene, start)
                inp = _input(s, tr)
            self._cases[scene, start] = Case(s, inp, _refine(inp))
        return self._cases[scene, start]


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> Pipeline:
    return Pipeline(tmp_path_factory.mktemp("plane_refinement"))


SCENES = pytest.mark.parametrize("scene", ["room", "box"])
STARTS = pytest.mark.parametrize("start", ["init", "consistency"])


def _smooth_noise(n: int, rng: np.random.Generator) -> Float64[np.ndarray, "n 3"]:
    """A smooth random curve per axis (one control value every 2 s) of unit RMS norm."""
    e = np.zeros((n, 3))
    at = np.arange(0, n + 40, 40)
    for axis in range(3):
        e[:, axis] = np.interp(np.arange(n), at, rng.normal(size=at.shape[0]))
    return e / float(np.sqrt(np.einsum("ni,ni->", e, e) / n))


def _degrade(s: Path, tr: Trajectory, seed: int = 0) -> RefinementInput:
    """Add a smooth error of 2 cm and 0.2 deg RMS that grows over 2 s from 0 at knot 0,
    which the gauge fixes."""
    sp, rng = tr.spline, np.random.default_rng(seed)
    fade = np.minimum(np.arange(sp.n_knots) / 40.0, 1.0)[:, None]
    r = sp.r @ so3_exp(np.radians(0.2) * fade * _smooth_noise(sp.n_knots, rng))
    p = sp.p + 0.02 * fade * _smooth_noise(sp.n_knots, rng)
    return _input(s, replace(tr, spline=Spline(sp.t0_ns, sp.dt_ns, r, p)))


def _check_converged(c: Case) -> None:
    """Pooled RMS within 10% of the noise, error below 1 cm, map tilt below 0.2 deg."""
    e = c.after
    assert abs(c.res.pmap.pooled_rms - 1.0) < 0.1
    assert e.pos_max < 0.01 and e.rot_max < 0.25, e
    assert e.tilt < 0.2, e
    assert all(c.res.converged)


def _check_no_worse(c: Case) -> None:
    """Position RMS and shape rotation RMS no larger than the input trajectory's."""
    before, after = c.before, c.after
    assert after.pos_rms <= before.pos_rms, (before, after)
    assert after.shape_rms <= before.shape_rms, (before, after)


@SCENES
@STARTS
def test_room_converges(pipeline: Pipeline, scene: str, start: str) -> None:
    """Implementation box: pooled RMS (eq:pooled-rms), trajectory error and map tilt, also
    with the moving box."""
    c = pipeline.case(scene, start)
    _check_converged(c)
    # Only the clock offset is free (sec:plane-refinement-schedule, step 4).
    assert c.res.rounds[-1].free == Free(clock_offset=True)
    np.testing.assert_array_equal(c.res.state.t_bl, c.inp.initial.t_bl)
    still = ~c.box
    assert _share(c.res, still, PLANAR) > 0.95
    assert _share(c.res, still, DYNAMIC) < 0.02


@SCENES
@STARTS
def test_room_is_no_worse_than_the_input(pipeline: Pipeline, scene: str, start: str) -> None:
    """Implementation box: position and shape rotation RMS no larger than the input's."""
    _check_no_worse(pipeline.case(scene, start))


@SCENES
@pytest.mark.parametrize("start", ["init", "consistency", "degraded"])
def test_no_healthy_segment_is_misplaced(pipeline: Pipeline, scene: str, start: str) -> None:
    """Without a ghost, the last vote finds no segment misplaced (sec:fs-votes)."""
    c = pipeline.case(scene, start)
    assert not c.res.misplaced.any(), c.res.verdict


def test_withheld_segment_rejoins(pipeline: Pipeline) -> None:
    """A healthy segment that the first vote takes for a ghost, before any solve, is judged
    afresh and rejoins (sec:fs-votes). This error seed provokes it."""
    s, tr = pipeline.trajectory("room", "consistency")
    inp = _degrade(s, tr, seed=2)
    c = Case(s, inp, _refine(inp))
    assert c.res.rounds[0].misplaced, "the seed no longer provokes a false verdict"
    assert not c.res.misplaced.any()
    _check_converged(c)
    _check_no_worse(c)


def test_moving_box_does_not_survive_as_a_surface(pipeline: Pipeline) -> None:
    """Implementation box: under 5% of the moving box's returns are planar. Its returns in
    planar voxels are found by the votes; the non-planar rest is left to meshing
    (sec:moving-objects)."""
    for start in ("init", "consistency"):
        c = pipeline.case("box", start)
        assert np.count_nonzero(c.box) > 10_000
        dynamic, planar = _share(c.res, c.box, DYNAMIC), _share(c.res, c.box, PLANAR)
        assert planar < 0.05, planar
        assert dynamic / (dynamic + planar) > 0.9, (dynamic, planar)


def test_outputs_and_figures(pipeline: Pipeline, tmp_path: Path) -> None:
    """sec:plane-refinement-output on the room from the initialiser, and the figures."""
    c = pipeline.case("room", "init")
    s, inp, res = c.session, c.inp, c.res
    everything = np.ones(res.label.shape[0], dtype=bool)
    tcfg = load_trajectory_config()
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
    assert [z["root_m"] for z in meta["sizes"]] == [2.0, 1.0, 0.5]
    assert sum(z["rounds"] for z in meta["sizes"]) == len(res.rounds)
    assert all(abs(z["pooled_rms"] - 1.0) < 0.1 for z in meta["sizes"])
    assert meta["calibration"]["free_clock_offset"] is True
    assert meta["calibration"]["free_extrinsic"] is False
    assert (out / "provenance.yaml").is_file()

    # Figures, with and without truth.
    truth_file = s / "truth" / "trajectory.npz"
    for d, truth in ((tmp_path / "a", truth_file), (tmp_path / "b", None)):
        for f in write_plots(d, inp, res, cfg, noise, truth):
            assert f.stat().st_size > 10_000, f

    # Reconstruction: nearly all planes lie on the true surfaces.
    names = ("x_world", "y_world", "z_world")
    points = s / "truth" / "points.parquet"
    x_true = np.stack([read_column(points, c).astype(np.float64) for c in names], axis=1)
    off = surface_error(res, _truth(s).spline, x_true, everything)
    assert float(np.nanmedian(off)) < 2e-3


@SCENES
def test_degraded_start(pipeline: Pipeline, scene: str) -> None:
    """Implementation box: the same criteria from the Chapter 6 trajectory plus a smooth
    error, also with the moving box."""
    c = pipeline.case(scene, "degraded")
    assert c.before.pos_rms > 0.015 and c.before.shape_rms > 0.15, c.before
    _check_converged(c)
    _check_no_worse(c)


@pytest.mark.parametrize("moving_object", [False, True], ids=["alone", "with_moving_box"])
def test_ghost_segment_is_flagged(tmp_path: Path, moving_object: bool) -> None:
    """Implementation box: a ghost segment that passed consistency is found by free space,
    withheld, and does not bend the rest; no healthy segment is withheld."""
    f = replace(
        load_synthetic_config().faults,
        ghost=True,
        ghost_start_s=14.0,
        ghost_duration_s=2.0,
        moving_object=moving_object,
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
    still = ~ghost & (read_column(s / "truth" / "points.parquet", "label") == 0)
    assert _share(res, still, PLANAR) > 0.95
    e = _errors(s, inp, res.state.spline)
    assert e.pos_max < 0.01, e
    out = write_outputs(
        s, inp, res, load_plane_refinement_config(), load_trajectory_config(), default_noise(), 0.0
    )
    listed = [m["segment"] for m in read_yaml(out / "meta.yaml")["misplaced_segments"]]
    assert listed == expected.tolist()


def test_clock_offset_is_recovered(tmp_path: Path) -> None:
    """Step 4 of the schedule: a 4 ms clock offset that the start ignores is found."""
    s = _generate(tmp_path / "clock", replace(load_synthetic_config().faults, clock_offset_s=4e-3))
    truth = _truth(s)
    assert truth.delta_lb_ns == 4_000_000
    inp = _input(s, replace(truth, delta_lb_ns=0))
    res = _refine(inp)
    assert res.state.delta_lb_s == pytest.approx(4e-3, abs=1e-4)
    np.testing.assert_array_equal(res.state.t_bl, truth.t_bl)  # E stays fixed
