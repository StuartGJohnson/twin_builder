"""The initialisation stage (spec Chapter 5, implementation box "initialisation").

Reads ``<session>/ingest/``; writes ``<session>/init/``:

* ``trajectory.npz``: knots and bias knots (Appendix A trajectory file);
* ``windows.parquet``: per-window quality records and suspect flags (sec:window-quality);
* ``map.npz``: the voxel map statistics, for reuse as a warm start (sec:init-map);
* ``body_mask.npz``: the ingest mask plus the second-pass voxels (sec:body-pass2);
* ``meta.yaml`` and ``provenance.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from twinlidar import _libs
from twinlidar.config import to_dict
from twinlidar.conventions import GRAVITY
from twinlidar.ingest.body_mask import VoxelGrid
from twinlidar.ingest.config import IngestConfig, load_ingest_config
from twinlidar.init.body_pass2 import (
    ChunkMask,
    Pass2Result,
    empty_chunk_mask,
    load_chunk_mask,
    second_pass,
)
from twinlidar.init.config import InitConfig
from twinlidar.init.odometry import (
    Odometry,
    OdometryResult,
    SessionData,
    WindowRecord,
    suspect_flags,
    with_usable,
)
from twinlidar.init.session import load_session
from twinlidar.provenance import write_provenance, write_yaml
from twinlidar.trajectory.config import TrajectoryConfig
from twinlidar.trajectory.fit import imu_gaps
from twinlidar.trajectory.io import Trajectory, save_trajectory

_MAX_RERUNS: int = 2  # sec:body-pass2, Re-run: one, and a second only if the mask changes again


@dataclass(frozen=True)
class InitResult:
    """Summary of an initialisation run.

    Attributes:
        odometry: the final odometry result.
        records: window records of the final run.
        degeneracy_ratio: per window, degeneracy relative to the session median.
        suspect: per window, the suspect flag.
        pass2: the last second-pass result (None if disabled).
        reruns: number of re-runs after the second pass.
        rerun_from_steps: first step of each re-run.
    """

    odometry: OdometryResult
    records: list[WindowRecord]
    degeneracy_ratio: np.ndarray
    suspect: np.ndarray
    pass2: Pass2Result | None
    reruns: int
    rerun_from_steps: tuple[int, ...]


def _masked_fraction(data: SessionData, usable: np.ndarray, rec: WindowRecord) -> float:
    a = int(np.searchsorted(data.t_ns, rec.t0_ns))
    b = int(np.searchsorted(data.t_ns, rec.t1_ns))
    return 1.0 - float(np.count_nonzero(usable[a:b])) / (b - a) if b > a else 0.0


def _ingest_mask(session_dir: Path, data: SessionData, icfg: IngestConfig) -> ChunkMask:
    path = session_dir / "ingest" / "body_mask.npz"
    if path.is_file():
        return load_chunk_mask(path)
    bm = icfg.body_mask
    grid = VoxelGrid.make(bm.voxel_m, bm.radius_m, bm.rig_boxes)
    return empty_chunk_mask(data.t_first_ns, data.t_last_ns, bm.chunk_s, grid)


def run_initialisation(
    data: SessionData,
    cfg: InitConfig,
    tcfg: TrajectoryConfig,
    mask: ChunkMask | None,
    gravity_m_s2: float = GRAVITY,
) -> InitResult:
    """Odometry, quality flags, second pass and re-runs (Chapter 5)."""
    res = Odometry(data, cfg, tcfg, gravity_m_s2).run()
    ratio, suspect = suspect_flags(res.records, cfg.quality)
    p2: Pass2Result | None = None
    reruns: list[int] = []
    if cfg.body_pass2.enabled and mask is not None:
        current = data
        prev_vox: np.ndarray | None = None
        sweep_ns = round(cfg.body_pass2.ray_sweep_s * 1e9)
        for _ in range(_MAX_RERUNS + 1):
            p2 = second_pass(current, res.store.spline(), mask, cfg.body_pass2, sweep_ns)
            if prev_vox is not None and np.array_equal(prev_vox, p2.mask.voxels):
                break  # the mask did not change again
            prev_vox = p2.mask.voxels
            flags = p2.mask.point_flags(data.t_ns, data.x_l) | ~data.usable
            usable = ~flags
            # Re-run from the first window whose masked fraction changed; every later
            # window, suspect ones included, is re-run with it. A suspect window whose
            # mask did not change would repeat its result exactly (the run is
            # deterministic), so it does not trigger a re-run on its own [I].
            changed = [
                i
                for i, r in enumerate(res.records)
                if abs(_masked_fraction(data, usable, r) - r.masked_fraction)
                > cfg.body_pass2.rerun_mask_change
            ]
            if not changed or len(reruns) == _MAX_RERUNS:
                break
            start = res.records[changed[0]].step
            current = with_usable(data, usable)
            res = Odometry(current, cfg, tcfg, gravity_m_s2).run(start, res)
            ratio, suspect = suspect_flags(res.records, cfg.quality)
            reruns.append(start)
    return InitResult(res, res.records, ratio, suspect, p2, len(reruns), tuple(reruns))


def _valid_knots(res: OdometryResult, data: SessionData, gap_s: float) -> np.ndarray:
    """Knots whose support [tau_{k-2}, tau_{k+2}] lies inside an IMU gap are invalid."""
    sp = res.store.spline()
    gaps = imu_gaps(sp.t_start_ns, sp.t_end_ns, data.imu_t_ns, gap_s)
    k = np.arange(sp.n_knots)
    lo = sp.t0_ns + (k - 2) * sp.dt_ns
    hi = sp.t0_ns + (k + 2) * sp.dt_ns
    valid = np.ones(sp.n_knots, dtype=bool)
    for g0, g1 in gaps.tolist():
        valid &= ~((lo >= g0) & (hi <= g1))
    return valid


def write_outputs(
    session_dir: Path,
    data: SessionData,
    result: InitResult,
    cfg: InitConfig,
    tcfg: TrajectoryConfig,
) -> Path:
    """Write ``<session>/init/`` (module docstring)."""
    out = session_dir / "init"
    out.mkdir(parents=True, exist_ok=True)
    res = result.odometry
    store = res.store
    bias_t = store.bias_t0_ns + np.arange(store.bg.shape[0], dtype=np.int64) * store.bias_dt_ns
    save_trajectory(
        out / "trajectory.npz",
        Trajectory(
            spline=store.spline(),
            bias_t_ns=bias_t,
            bias_gyro=store.bg.copy(),
            bias_acc=store.ba.copy(),
            t_bl=data.t_bl,
            delta_lb_ns=0,
            valid=_valid_knots(res, data, tcfg.fit.imu_gap_flag_s),
        ),
    )
    pa = _libs.pyarrow()
    pq = _libs.parquet()
    recs = result.records
    cols: dict[str, Any] = {  # Any: column arrays of mixed dtypes
        name: np.array([getattr(r, name) for r in recs])
        for name in WindowRecord.__dataclass_fields__
    }
    cols["degeneracy_ratio"] = result.degeneracy_ratio
    cols["suspect"] = result.suspect
    pq.write_table(pa.table(cols), out / "windows.parquet")
    map_arrays: dict[str, Any] = res.voxel_map.arrays()  # Any: npz members
    np.savez_compressed(out / "map.npz", **map_arrays)
    p2 = result.pass2
    if p2 is not None:
        p2.mask.save(
            out / "body_mask.npz",
            {"pass2_voxels": p2.added, "pass2_offsets": p2.added_offsets},
        )
    write_yaml(
        out / "meta.yaml",
        {
            "steps": len(recs),
            "suspect_windows": int(np.count_nonzero(result.suspect)),
            "static_start_found": data.static_found,
            "static_gyro_bias_rad_s": res.static.gyro_bias.tolist(),
            "static_acc_bias_m_s2": res.static.acc_bias.tolist(),
            "map_voxels": res.voxel_map.n_voxels,
            "map_planes": int(np.count_nonzero(res.voxel_map.is_plane[: res.voxel_map.n_voxels])),
            "pass2": None
            if p2 is None
            else {
                "tested": p2.n_tested,
                "testable": p2.n_testable,
                "contradicted": p2.n_contradicted,
                "voxels_added": int(p2.added.shape[0]),
                "reruns": result.reruns,
                "rerun_from_steps": list(result.rerun_from_steps),
            },
            "health_flags": (["no_static_start"] if not data.static_found else [])
            + (["suspect_windows"] if np.any(result.suspect) else []),
        },
    )
    ing = session_dir / "ingest"
    inputs = [ing / n for n in ("points.parquet", "imu.parquet", "meta.yaml", "body_mask.npz")]
    write_provenance(
        out,
        "init",
        {"init": to_dict(cfg), "trajectory": to_dict(tcfg)},
        [p for p in inputs if p.is_file()],
    )
    return out


def run_init_stage(
    session_dir: Path,
    cfg: InitConfig,
    tcfg: TrajectoryConfig,
    icfg: IngestConfig | None = None,
) -> InitResult:
    """Run the stage on ``<session_dir>/ingest`` and write ``<session_dir>/init``."""
    data = load_session(session_dir)
    mask = _ingest_mask(session_dir, data, icfg or load_ingest_config())
    result = run_initialisation(data, cfg, tcfg, mask)
    write_outputs(session_dir, data, result, cfg, tcfg)
    return result
