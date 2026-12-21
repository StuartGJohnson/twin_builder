"""The global consistency stage (spec Chapter 6, implementation box "global consistency").

Reads ``<session>/ingest/`` and ``<session>/init/``; writes ``<session>/consistency/``:

* ``trajectory.npz``: the corrected spline (Appendix A trajectory file);
* ``segments.parquet``: segment spans, anchors, status (trusted, re-registered,
  excluded) and quality flags;
* ``graph.npz``: initial and solved anchors, edges with their measurements,
  information, GNC weights, residuals and free-space violation rates;
* ``meta.yaml`` and ``provenance.yaml``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar import _libs
from twinlidar.config import to_dict
from twinlidar.consistency.config import ConsistencyConfig
from twinlidar.consistency.freespace import Surfels, subsample_rays, surfels, violation_rate
from twinlidar.consistency.hypotheses import (
    Hypothesis,
    PairLog,
    SegmentClouds,
    candidate_pairs,
    hypotheses_for_pair,
    hypothesis_edges,
    occupancy,
    segment_clouds,
)
from twinlidar.consistency.pose_graph import (
    Edges,
    edge_residuals,
    odometry_edges,
    solve_graph,
)
from twinlidar.consistency.registration import gicp, prepare_cloud
from twinlidar.consistency.segments import (
    Cuts,
    Segment,
    anchor_poses,
    build_segments,
    cut_session,
    relative_motion,
)
from twinlidar.conventions import GRAVITY, se3_inverse
from twinlidar.init.body_pass2 import load_chunk_mask
from twinlidar.init.config import InitConfig, load_init_config
from twinlidar.init.odometry import SessionData, with_usable
from twinlidar.init.session import load_session
from twinlidar.provenance import write_provenance, write_yaml
from twinlidar.trajectory.config import TrajectoryConfig
from twinlidar.trajectory.fit import FitResult, ImuSamples, fit_to_poses, imu_gaps
from twinlidar.trajectory.io import Trajectory, load_trajectory, save_trajectory
from twinlidar.trajectory.spline import Spline

STATUS: tuple[str, ...] = ("trusted", "re-registered", "excluded")


@dataclass(frozen=True)
class ConsistencyInput:
    """What the stage reads: session data (with the init mask), the initial trajectory
    and the suspect window times."""

    data: SessionData
    initial: Trajectory
    suspect_ns: Int64[np.ndarray, " S"]


@dataclass(frozen=True)
class ConsistencyResult:
    """Outcome of the stage.

    Attributes:
        cuts: segment spans and suspect cuts.
        segments: segment clouds (initial anchors).
        t_ws0: initial anchors, shape (J, 4, 4).
        t_ws: corrected anchors, shape (J, 4, 4).
        edges: all edges (odometry first, then every hypothesis).
        hypotheses: the hypotheses behind the loop edges, in edge order.
        weights: final GNC weight per edge (0 for edges removed by free space).
        residual: normalised residual per edge at the final anchors.
        fs_rate: max(v_ij, v_ji) per edge (NaN where not checked or no verdict).
        fs_checked: the edge was checked against free space.
        fs_rejected: edges removed by free-space verification.
        status: per segment index into STATUS.
        pairs: per candidate pair, what was tried.
        fit: the spline fit to the corrected poses.
        robust_vs_plain_m: largest anchor difference between the GNC and the plain
            least-squares solutions over the final edges (m), a consistency check.
    """

    cuts: Cuts
    segments: list[Segment]
    t_ws0: Float64[np.ndarray, "J 4 4"]
    t_ws: Float64[np.ndarray, "J 4 4"]
    edges: Edges
    hypotheses: list[Hypothesis]
    weights: Float64[np.ndarray, " E"]
    residual: Float64[np.ndarray, " E"]
    fs_rate: Float64[np.ndarray, " E"]
    fs_checked: Bool[np.ndarray, " E"]
    fs_rejected: Bool[np.ndarray, " E"]
    status: Int64[np.ndarray, " J"]
    pairs: list[PairLog]
    fit: FitResult
    robust_vs_plain_m: float


def load_input(session_dir: Path) -> ConsistencyInput:
    """Session data with the init body mask applied, the initial trajectory, and the
    suspect windows' times (midpoints of their new intervals)."""
    data = load_session(session_dir)
    init = session_dir / "init"
    mask_path = init / "body_mask.npz"
    if mask_path.is_file():
        flags = load_chunk_mask(mask_path).point_flags(data.t_ns, data.x_l)
        data = with_usable(data, data.usable & ~flags)
    pq = _libs.parquet()
    w = pq.read_table(init / "windows.parquet", columns=["t0_ns", "t1_ns", "suspect"])
    t0 = np.asarray(w.column("t0_ns").to_numpy(), dtype=np.int64)
    t1 = np.asarray(w.column("t1_ns").to_numpy(), dtype=np.int64)
    sus = np.asarray(w.column("suspect").to_numpy(), dtype=bool)
    return ConsistencyInput(data, load_trajectory(init / "trajectory.npz"), ((t0 + t1) // 2)[sus])


@dataclass(frozen=True)
class FreeSpaceData:
    """Per segment: its surfels and the indices of its subsampled rays (sec:fs-verification)."""

    surfels: list[Surfels]
    rays: list[Int64[np.ndarray, " R"]]


def free_space_data(segs: list[Segment], cfg: ConsistencyConfig) -> FreeSpaceData:
    """Surfels and ray subsamples (fixed seed per segment) of every segment."""
    fs = cfg.free_space
    return FreeSpaceData(
        [surfels(s.x_s, fs) for s in segs],
        [subsample_rays(s.x_s, fs.ray_cell_m, np.random.default_rng([0, s.index])) for s in segs],
    )


def _fs_rate(
    a: Segment,
    b_surf: Surfels,
    rays_a: np.ndarray,
    t_ba: Float64[np.ndarray, "4 4"],
    cfg: ConsistencyConfig,
    icfg: InitConfig,
) -> float | None:
    """v_ab: rays of segment a (placed in b's frame by T_ba) against b's surfels; None
    (no verdict) when fewer than ``min_reach_rays`` rays reach them (sec:fs-verification)."""
    o = a.o_s[rays_a].astype(np.float64) @ t_ba[:3, :3].T + t_ba[:3, 3]
    x = a.x_s[rays_a].astype(np.float64) @ t_ba[:3, :3].T + t_ba[:3, 3]
    rate, _, n_reach = violation_rate(
        o, x, b_surf, cfg.free_space, icfg.window.sigma_r_m, icfg.window.sigma_perp_rad
    )
    return rate if n_reach >= cfg.free_space.min_reach_rays else None


def edge_violation_rate(
    segs: list[Segment],
    fsd: FreeSpaceData,
    i: int,
    j: int,
    z: Float64[np.ndarray, "4 4"],
    cfg: ConsistencyConfig,
    icfg: InitConfig,
) -> float:
    """max(v_ij, v_ji) of an edge Z = T_SiSj over the directions that give a verdict;
    NaN when neither does (sec:fs-verification)."""
    v_ij = _fs_rate(segs[i], fsd.surfels[j], fsd.rays[i], se3_inverse(z), cfg, icfg)
    v_ji = _fs_rate(segs[j], fsd.surfels[i], fsd.rays[j], z, cfg, icfg)
    v = [r for r in (v_ij, v_ji) if r is not None]
    return max(v) if v else float("nan")


def prepare_segments(inp: ConsistencyInput, cfg: ConsistencyConfig) -> tuple[Cuts, list[Segment]]:
    """Cut the session and build the segment clouds from the initial trajectory
    (sec:segments)."""
    data, sp = inp.data, inp.initial.spline
    t_a = max(int(sp.t_start_ns), int(data.t_ns[0]))
    t_b = min(int(sp.t_end_ns), int(data.t_ns[-1]) + 1)
    cuts = cut_session(t_a, t_b, inp.suspect_ns, cfg.segments)
    return cuts, build_segments(data, sp, cuts)


def generate_hypotheses(
    cuts: Cuts,
    segs: list[Segment],
    cfg: ConsistencyConfig,
    clouds: SegmentClouds | None = None,
) -> tuple[list[Hypothesis], list[PairLog]]:
    """Hypotheses for every overlap candidate pair, from the segments' anchors
    (sec:hypotheses); segments next to a suspect cut also get the 4-DoF search."""
    clouds = clouds or segment_clouds(segs, cfg)
    t_ws0 = np.stack([s.t_ws for s in segs])
    untrusted = cuts.untrusted()
    occ = occupancy(segs, t_ws0, cfg.overlap.voxel_m)
    hyps: list[Hypothesis] = []
    logs: list[PairLog] = []
    for i, j, ratio in candidate_pairs(occ, cfg.overlap):
        log = PairLog(i, j, ratio)
        init_ij = se3_inverse(t_ws0[i]) @ t_ws0[j]
        hyps += hypotheses_for_pair(
            i, j, clouds, init_ij, bool(untrusted[i] or untrusted[j]), cfg, log
        )
        logs.append(log)
    return hyps, logs


def run_consistency(
    inp: ConsistencyInput,
    cfg: ConsistencyConfig,
    tcfg: TrajectoryConfig,
    icfg: InitConfig | None = None,
    gravity_m_s2: float = GRAVITY,
    extra_hypotheses: list[Hypothesis] | None = None,
    prepared: tuple[Cuts, list[Segment]] | None = None,
    hypotheses: tuple[list[Hypothesis], list[PairLog]] | None = None,
) -> ConsistencyResult:
    """Chapter 6 on one session.

    Args:
        inp: session data, initial trajectory and suspect times.
        cfg: stage parameters.
        tcfg: knots, IMU noise, gauge priors and fit settings.
        icfg: sigma_r and sigma_perp for the free-space margin (default config).
        gravity_m_s2: g.
        extra_hypotheses: hypotheses appended to the generated ones (tests inject
            deliberately wrong ones here).
        prepared: cuts and segments from :func:`prepare_segments` (default: built
            here); a segment's ``t_ws`` is its initial anchor in the graph.
        hypotheses: hypotheses and pair logs from :func:`generate_hypotheses` for these
            segments (default: generated here).
    """
    icfg = icfg or load_init_config()
    data, sp = inp.data, inp.initial.spline
    cuts, segs = prepare_segments(inp, cfg) if prepared is None else prepared
    t_ws0 = np.stack([s.t_ws for s in segs])
    anchor_ns = np.array([s.anchor_ns for s in segs], dtype=np.int64)

    # Edges: odometry, then hypotheses of every overlap candidate.
    odo = odometry_edges(t_ws0, anchor_ns, cuts.suspect_cut, cfg.odometry)
    clouds = segment_clouds(segs, cfg)
    hyps, logs = generate_hypotheses(cuts, segs, cfg, clouds) if hypotheses is None else hypotheses
    hyps = [*hyps, *(extra_hypotheses or [])]
    loops = hypothesis_edges(hyps)
    edges = Edges.concat(odo, loops)
    n_odo = odo.n

    # Robust solve, then free-space verification and re-solve.
    fsd = free_space_data(segs, cfg)
    fs_rate = np.full(edges.n, np.nan)
    checked = np.zeros(edges.n, dtype=bool)
    active = np.ones(edges.n, dtype=bool)
    rejected = np.zeros(edges.n, dtype=bool)

    def rate(e: int) -> float:
        if not checked[e]:
            i, j = int(edges.i[e]), int(edges.j[e])
            fs_rate[e] = edge_violation_rate(segs, fsd, i, j, edges.z[e], cfg, icfg)
            checked[e] = True
        return float(fs_rate[e])

    sol = solve_graph(t_ws0, edges.subset(active), cfg.graph, tcfg.priors)
    for _ in range(cfg.free_space.max_rounds):
        w = np.zeros(edges.n)
        w[active] = sol.weights
        drop = np.zeros(edges.n, dtype=bool)
        loop_idx = np.arange(n_odo, edges.n)
        for g in np.unique(edges.group[loop_idx]):
            members = loop_idx[(edges.group[loop_idx] == g) & active[loop_idx]]
            if members.shape[0] > 1:  # competing hypotheses: keep the lowest rate
                rates = np.array([rate(int(e)) for e in members])
                ranked = members[
                    ~np.isnan(rates)
                ]  # no verdict: left to the graph (sec:fs-verification)
                if ranked.shape[0] > 1:
                    best = int(ranked[int(np.argmin(rates[~np.isnan(rates)]))])
                    drop[ranked[ranked != best]] = True
        for e in loop_idx[active[loop_idx] & (w[loop_idx] > 0.5)]:
            if rate(int(e)) > cfg.free_space.max_violation_rate:
                drop[e] = True
        if not np.any(drop):
            break
        active &= ~drop
        rejected |= drop
        sol = solve_graph(t_ws0, edges.subset(active), cfg.graph, tcfg.priors)

    weights = np.zeros(edges.n)
    weights[active] = sol.weights
    t_ws = sol.t_ws.copy()

    # Bad segments: both odometry edges off and no accepted loop edge.
    status = np.zeros(cuts.n, dtype=np.int64)
    res_all = edge_residuals(t_ws, edges)
    limit = math.sqrt(cfg.graph.tls_c2)
    accepted_loop = np.zeros(cuts.n, dtype=bool)
    for e in range(n_odo, edges.n):
        if weights[e] > 0.5:
            accepted_loop[edges.i[e]] = True
            accepted_loop[edges.j[e]] = True
    for j in range(cuts.n):
        odo_e = [e for e in (j - 1, j) if 0 <= e < n_odo]
        if not odo_e or accepted_loop[j] or not all(res_all[e] > limit for e in odo_e):
            continue
        nb = [k for k in (j - 1, j + 1) if 0 <= k < cuts.n]
        x_w = np.concatenate(
            [segs[k].x_s.astype(np.float64) @ t_ws[k, :3, :3].T + t_ws[k, :3, 3] for k in nb]
        )
        rc = cfg.registration
        target = prepare_cloud(
            x_w,
            rc.local_voxel_m,
            rc.gicp_neighbours,
            cfg.overlap.voxel_m,
            rc.gicp_max_points,
            [cfg.global_search.seed, j],
        )
        reg = gicp(target, clouds.gicp[j], t_ws[j], rc)
        if reg.accepted:
            t_ws[j] = reg.t_ts
            status[j] = 1
        else:
            status[j] = 2

    # Check: plain least squares over the same edges (equal when every edge is correct).
    plain = solve_graph(t_ws0, edges.subset(active), cfg.graph, tcfg.priors, robust=False)
    robust_vs_plain = float(
        np.max(np.linalg.norm(plain.t_ws[:, :3, 3] - sol.t_ws[:, :3, 3], axis=1))
    )

    fit = fit_corrected(segs, cuts, t_ws, status, sp, inp.initial, data, cfg, tcfg, gravity_m_s2)
    return ConsistencyResult(
        cuts,
        segs,
        t_ws0,
        t_ws,
        edges,
        hyps,
        weights,
        edge_residuals(t_ws, edges),
        fs_rate,
        checked,
        rejected,
        status,
        logs,
        fit,
        robust_vs_plain,
    )


def corrected_samples(
    segs: list[Segment],
    t_ws: Float64[np.ndarray, "J 4 4"],
    status: Int64[np.ndarray, " J"],
    spline0: Spline,
    hz: float,
) -> tuple[Int64[np.ndarray, " M"], Float64[np.ndarray, "M 4 4"]]:
    """Poses T_WS_j T_SjB(tau) sampled at ``hz`` over every segment not excluded.

    T_SjB(tau) is the initial spline's motion relative to its own pose at the anchor
    (sec:segments), whatever anchor the graph started from.
    """
    step = round(1e9 / hz)
    spans = Cuts(
        np.array([s.t0_ns for s in segs], dtype=np.int64),
        np.array([s.t1_ns for s in segs], dtype=np.int64),
        np.zeros(len(segs), dtype=bool),
    )
    _, t_ws_spline = anchor_poses(spline0, spans)
    ts: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    for s in segs:
        if status[s.index] == 2:
            continue
        tau = np.arange(s.t0_ns, s.t1_ns, step, dtype=np.int64)
        tau = tau[(tau >= spline0.t_start_ns) & (tau < spline0.t_end_ns)]
        ts.append(tau)
        ps.append(t_ws[s.index] @ relative_motion(spline0, t_ws_spline[s.index], tau))
    return np.concatenate(ts), np.concatenate(ps)


def fit_corrected(
    segs: list[Segment],
    cuts: Cuts,
    t_ws: Float64[np.ndarray, "J 4 4"],
    status: Int64[np.ndarray, " J"],
    spline0: Spline,
    initial: Trajectory,
    data: SessionData,
    cfg: ConsistencyConfig,
    tcfg: TrajectoryConfig,
    gravity_m_s2: float,
) -> FitResult:
    """Spline fit with IMU terms to the corrected 20 Hz poses, on the session's knot grid
    (sec:spline-fit)."""
    del cuts
    t, poses = corrected_samples(segs, t_ws, status, spline0, cfg.output.sample_hz)
    imu = ImuSamples(data.imu_t_ns, data.gyro, data.acc)
    bias_t0 = int(initial.bias_t_ns[0]) if initial.bias_t_ns.shape[0] else None
    return fit_to_poses(
        t,
        poses,
        tcfg,
        imu=imu,
        bias_t0_ns=bias_t0,
        initial_gyro_bias=initial.bias_gyro[0] if initial.bias_gyro.shape[0] else None,
        initial_acc_bias=initial.bias_acc[0] if initial.bias_acc.shape[0] else None,
        gravity_m_s2=gravity_m_s2,
        grid=(int(spline0.t0_ns), int(spline0.n_knots)),
    )


def write_outputs(
    session_dir: Path,
    inp: ConsistencyInput,
    res: ConsistencyResult,
    cfg: ConsistencyConfig,
    tcfg: TrajectoryConfig,
    seconds: float,
) -> Path:
    """Write ``<session>/consistency/`` (module docstring)."""
    out = session_dir / "consistency"
    out.mkdir(parents=True, exist_ok=True)
    sp = res.fit.spline
    gaps = imu_gaps(sp.t_start_ns, sp.t_end_ns, inp.data.imu_t_ns, tcfg.fit.imu_gap_flag_s)
    k = np.arange(sp.n_knots)
    lo, hi = sp.t0_ns + (k - 2) * sp.dt_ns, sp.t0_ns + (k + 2) * sp.dt_ns
    valid = np.ones(sp.n_knots, dtype=bool)
    for g0, g1 in gaps.tolist():
        valid &= ~((lo >= g0) & (hi <= g1))
    b = res.fit.bias
    save_trajectory(
        out / "trajectory.npz",
        Trajectory(
            spline=sp,
            bias_t_ns=b.t0_ns + np.arange(b.gyro.shape[0], dtype=np.int64) * b.dt_ns,
            bias_gyro=b.gyro,
            bias_acc=b.acc,
            t_bl=inp.initial.t_bl,
            delta_lb_ns=inp.initial.delta_lb_ns,
            valid=valid,
        ),
    )
    pa, pq = _libs.pyarrow(), _libs.parquet()
    n_odo = res.cuts.n - 1
    odo_res = np.full((res.cuts.n, 2), np.nan)
    for j in range(res.cuts.n):
        if j > 0:
            odo_res[j, 0] = res.residual[j - 1]
        if j < n_odo:
            odo_res[j, 1] = res.residual[j]
    seg_cols: dict[str, Any] = {  # Any: column arrays of mixed dtypes
        "segment": np.arange(res.cuts.n),
        "t0_ns": res.cuts.t0_ns,
        "t1_ns": res.cuts.t1_ns,
        "anchor_ns": np.array([s.anchor_ns for s in res.segments], dtype=np.int64),
        "n_points": np.array([s.n_points for s in res.segments], dtype=np.int64),
        "suspect_cut_after": res.cuts.suspect_cut,
        "untrusted": res.cuts.untrusted(),
        "status": np.array([STATUS[int(s)] for s in res.status.tolist()]),
        "odometry_residual_before": odo_res[:, 0],
        "odometry_residual_after": odo_res[:, 1],
        "correction_m": np.linalg.norm((se3_inverse(res.t_ws0) @ res.t_ws)[:, :3, 3], axis=1),
    }
    pq.write_table(pa.table(seg_cols), out / "segments.parquet")
    source = np.array(["odometry"] * n_odo + [h.source for h in res.hypotheses])
    np.savez_compressed(
        out / "graph.npz",
        anchors_initial=res.t_ws0,
        anchors=res.t_ws,
        edge_i=res.edges.i,
        edge_j=res.edges.j,
        edge_z=res.edges.z,
        edge_info=res.edges.info,
        edge_odometry=res.edges.odometry,
        edge_trusted=res.edges.trusted,
        edge_group=res.edges.group,
        edge_source=source,
        edge_weight=res.weights,
        edge_residual=res.residual,
        edge_fs_rate=res.fs_rate,
        edge_fs_checked=res.fs_checked,
        edge_fs_rejected=res.fs_rejected,
    )
    loops = slice(n_odo, res.edges.n)
    write_yaml(
        out / "meta.yaml",
        {
            "segments": res.cuts.n,
            "suspect_cuts": int(np.count_nonzero(res.cuts.suspect_cut)),
            "candidate_pairs": len(res.pairs),
            "hypotheses": len(res.hypotheses),
            "loop_edges_accepted": int(np.count_nonzero(res.weights[loops] > 0.5)),
            "loop_edges_fs_rejected": int(np.count_nonzero(res.fs_rejected[loops])),
            "status_counts": {
                s: int(np.count_nonzero(res.status == i)) for i, s in enumerate(STATUS)
            },
            "excluded_segments": [int(j) for j in np.flatnonzero(res.status == 2)],
            "robust_vs_plain_m": res.robust_vs_plain_m,
            "fit_flags": list(res.fit.flags),
            "seconds": round(seconds, 1),
        },
    )
    write_provenance(
        out,
        "consistency",
        {"consistency": to_dict(cfg), "trajectory": to_dict(tcfg)},
        [
            p
            for p in (
                session_dir / "init" / "trajectory.npz",
                session_dir / "init" / "windows.parquet",
                session_dir / "init" / "body_mask.npz",
                session_dir / "ingest" / "points.parquet",
            )
            if p.is_file()
        ],
    )
    return out


def run_consistency_stage(
    session_dir: Path, cfg: ConsistencyConfig, tcfg: TrajectoryConfig
) -> ConsistencyResult:
    """Run the stage on ``<session_dir>`` and write ``<session_dir>/consistency``."""
    start = time.monotonic()
    inp = load_input(session_dir)
    res = run_consistency(inp, cfg, tcfg)
    write_outputs(session_dir, inp, res, cfg, tcfg, time.monotonic() - start)
    return res
