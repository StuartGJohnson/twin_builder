"""The plane refinement stage (spec Chapter 7, implementation box "plane refinement").

Reads ``<session>/ingest/``, the body mask of ``<session>/init/`` and
``<session>/consistency/``; writes ``<session>/plane_refinement/``:

* ``trajectory.npz``: the refined spline, biases, T_BL and delta_LB (Appendix A file);
* ``planes.parquet``: one row per planar voxel;
* ``points.parquet``: one row per ingested point, in the same order: label, voxel plane
  and position in W;
* ``meta.yaml`` (fit quality and rounds per size, misplaced segments) and ``provenance.yaml``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from twinlidar import _libs
from twinlidar.config import to_dict
from twinlidar.init.body_pass2 import load_chunk_mask
from twinlidar.init.config import load_init_config
from twinlidar.init.odometry import SessionData, with_usable
from twinlidar.init.session import load_session
from twinlidar.plane_refinement.config import PlaneRefinementConfig
from twinlidar.plane_refinement.refine import (
    LABELS,
    RefinementResult,
    RoundRecord,
    Segments,
    refine_planes,
)
from twinlidar.plane_refinement.voxels import NoiseModel
from twinlidar.provenance import write_provenance, write_yaml
from twinlidar.trajectory.config import TrajectoryConfig
from twinlidar.trajectory.io import Trajectory, load_trajectory, save_trajectory


@dataclass(frozen=True)
class RefinementInput:
    """What the stage works on: the session, the starting trajectory and its segments."""

    data: SessionData
    initial: Trajectory
    segments: Segments


def default_noise() -> NoiseModel:
    """sigma_r and sigma_perp, shared with the initialiser (``configs/init.yaml``)."""
    w = load_init_config().window
    return NoiseModel(w.sigma_r_m, w.sigma_perp_rad)


def load_input(session_dir: Path) -> RefinementInput:
    """The session with the init body mask applied, and the Chapter 6 results."""
    data = load_session(session_dir)
    mask_path = session_dir / "init" / "body_mask.npz"
    if mask_path.is_file():
        flags = load_chunk_mask(mask_path).point_flags(data.t_ns, data.x_l)
        data = with_usable(data, data.usable & ~flags)
    con = session_dir / "consistency"
    seg = _libs.parquet().read_table(con / "segments.parquet", columns=["t0_ns", "t1_ns", "status"])
    segments = Segments(
        np.asarray(seg.column("t0_ns").to_numpy(), dtype=np.int64),
        np.asarray(seg.column("t1_ns").to_numpy(), dtype=np.int64),
        np.array([s == "excluded" for s in seg.column("status").to_pylist()], dtype=bool),
    )
    return RefinementInput(data, load_trajectory(con / "trajectory.npz"), segments)


def _write_tables(out: Path, res: RefinementResult) -> None:
    pa, pq = _libs.pyarrow(), _libs.parquet()
    pm = res.pmap
    planes: dict[str, Any] = {  # Any: column arrays of mixed dtypes
        "plane": np.arange(pm.n_leaves),
        "voxel_size": pm.size,
        "n_points": pm.n,
        "weight": pm.weight,
        "thickness": pm.rms,
        "thickness_expected": pm.expected_rms,
    }
    for name, a in (("lo", pm.lo), ("centre", pm.centre), ("normal", pm.normal)):
        planes |= {f"{name}_{ax}": a[:, i] for i, ax in enumerate("xyz")}
    planes |= {f"lambda_{i}": pm.lam[:, i] for i in range(3)}
    pq.write_table(pa.table(planes), out / "planes.parquet")

    n = res.label.shape[0]
    plane = np.full(n, -1, dtype=np.int32)
    plane[res.index] = pm.leaf
    x_w = np.full((n, 3), np.nan, dtype=np.float32)
    x_w[res.index] = res.rays.x
    names = pa.array(list(LABELS))
    points: dict[str, Any] = {  # Any: Arrow and NumPy columns
        "label": pa.DictionaryArray.from_arrays(pa.array(res.label), names),
        "plane": plane,
        "x": x_w[:, 0],
        "y": x_w[:, 1],
        "z": x_w[:, 2],
    }
    pq.write_table(pa.table(points), out / "points.parquet")


def _size_summary(
    res: RefinementResult, root_m: float, converged: bool
) -> dict[str, float | int | bool]:
    """Rounds and fit quality (eq:pooled-rms, at the last refit) of one root size."""
    rounds = [r for r in res.rounds if r.root_m == root_m]
    return {
        "root_m": root_m,
        "rounds": len(rounds),
        "converged": converged,
        "pooled_rms": rounds[-1].pooled_rms,
    }


def write_outputs(
    session_dir: Path,
    inp: RefinementInput,
    res: RefinementResult,
    cfg: PlaneRefinementConfig,
    tcfg: TrajectoryConfig,
    noise: NoiseModel,
    seconds: float,
) -> Path:
    """Write ``<session>/plane_refinement/`` (module docstring)."""
    out = session_dir / "plane_refinement"
    out.mkdir(parents=True, exist_ok=True)
    s = res.state
    save_trajectory(
        out / "trajectory.npz",
        Trajectory(
            spline=s.spline,
            bias_t_ns=s.bias.t0_ns + np.arange(s.bias.n_knots, dtype=np.int64) * s.bias.dt_ns,
            bias_gyro=s.bias.gyro,
            bias_acc=s.bias.acc,
            t_bl=s.t_bl,
            delta_lb_ns=round(s.delta_lb_s * 1e9),
            valid=inp.initial.valid,
        ),
    )
    _write_tables(out, res)
    pm = res.pmap
    write_yaml(
        out / "meta.yaml",
        {
            "sizes": [
                _size_summary(res, root_m, ok)
                for root_m, ok in zip(cfg.voxels.root_m, res.converged, strict=True)
            ],
            "planes": pm.n_leaves,
            "pooled_rms": pm.pooled_rms,
            "thickness_median_m": float(np.median(pm.rms)),
            "labels": {
                name: int(np.count_nonzero(res.label == i)) for i, name in enumerate(LABELS)
            },
            "misplaced_segments": [
                {
                    "segment": j,
                    "share": float(res.verdict.share[j]),
                    "owned_planes": int(res.verdict.owned[j]),
                    "flagged_planes": int(res.verdict.owned_flagged[j]),
                }
                for j in np.flatnonzero(res.misplaced).tolist()
            ],
            "calibration": {
                "excitation_rad2_s": res.excitation_rad2_s,
                "free_clock_offset": any(r.free.clock_offset for r in res.rounds),
                "free_extrinsic": any(r.free.extrinsic for r in res.rounds),
                "delta_lb_s": s.delta_lb_s,
                "p_bl_change_m": (s.t_bl[:3, 3] - inp.initial.t_bl[:3, 3]).tolist(),
            },
            "rounds": [asdict(r) | {"misplaced": list(r.misplaced)} for r in res.rounds],
            "seconds": round(seconds, 1),
        },
    )
    write_provenance(
        out,
        "plane_refinement",
        {"plane_refinement": to_dict(cfg), "trajectory": to_dict(tcfg), "noise": asdict(noise)},
        [
            p
            for p in (
                session_dir / "consistency" / "trajectory.npz",
                session_dir / "consistency" / "segments.parquet",
                session_dir / "init" / "body_mask.npz",
                session_dir / "ingest" / "points.parquet",
            )
            if p.is_file()
        ],
    )
    return out


def run_plane_refinement_stage(
    session_dir: Path,
    cfg: PlaneRefinementConfig,
    tcfg: TrajectoryConfig,
    report: Callable[[RoundRecord], None] | None = None,
) -> tuple[RefinementInput, RefinementResult]:
    """Run the stage on ``<session_dir>`` and write ``<session_dir>/plane_refinement``."""
    start = time.monotonic()
    inp = load_input(session_dir)
    noise = default_noise()
    res = refine_planes(inp.data, inp.initial, inp.segments, cfg, tcfg, noise, report=report)
    write_outputs(session_dir, inp, res, cfg, tcfg, noise, time.monotonic() - start)
    return inp, res
