"""Outer schedule of plane refinement (sec:plane-refinement-schedule).

Coarse to fine over the root voxel sizes; at each size, outer rounds place the returns
with the current spline, rebuild the adaptive map, take free-space votes every second round,
associate returns with planes and run a short inner solve with the planes frozen.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float64, Int8, Int64

from twinlidar.conventions import GRAVITY
from twinlidar.init.odometry import SessionData
from twinlidar.init.window import subsample
from twinlidar.plane_refinement.config import AssociationConfig, PlaneRefinementConfig
from twinlidar.plane_refinement.freespace import (
    SegmentVerdict,
    Votes,
    free_space_votes,
    judge_segments,
)
from twinlidar.plane_refinement.motion import MotionResult, motion_check
from twinlidar.plane_refinement.residuals import PlaneTerms, limit_groups, place_returns
from twinlidar.plane_refinement.solver import State, priors_from, solve_inner
from twinlidar.plane_refinement.voxels import (
    NoiseModel,
    PlaneMap,
    Rays,
    build_leaves,
    normal_variance,
)
from twinlidar.trajectory.config import TrajectoryConfig
from twinlidar.trajectory.fit import ImuSamples
from twinlidar.trajectory.io import Trajectory
from twinlidar.trajectory.residuals import BiasKnots
from twinlidar.trajectory.spline import Spline, segment

# Per-return labels (Chapter 7, Output).
UNUSED: int = 0  # never placed: body-masked, near the ends, or in a segment Chapter 6 excluded
PLANAR: int = 1  # planar inlier
NON_PLANAR: int = 2
OUTLIER: int = 3  # gated: beyond 3 sigma_n or 80 deg incidence
DYNAMIC: int = 4  # in a leaf flagged by free space, or in a moving cell (sec:motion-check)
MISPLACED: int = 5  # in a misplaced segment
LABELS: tuple[str, ...] = (
    "unused",
    "planar",
    "non_planar",
    "outlier",
    "dynamic",
    "misplaced_segment",
)


@dataclass(frozen=True)
class Segments:
    """Segment spans of Chapter 6, for the free-space verdicts.

    Attributes:
        t0_ns, t1_ns: span [t0, t1) of each segment (ns), shape (J,).
        excluded: segments Chapter 6 excluded, shape (J,).
    """

    t0_ns: Int64[np.ndarray, " J"]
    t1_ns: Int64[np.ndarray, " J"]
    excluded: Bool[np.ndarray, " J"]

    @property
    def n(self) -> int:
        return int(self.t0_ns.shape[0])

    def of(self, t_ns: Int64[np.ndarray, " N"]) -> Int64[np.ndarray, " N"]:
        """Segment of each time, -1 outside all of them."""
        j = np.searchsorted(self.t0_ns, t_ns, side="right") - 1
        inside = (j >= 0) & (t_ns < self.t1_ns[np.maximum(j, 0)])
        return np.where(inside, j, -1).astype(np.int64)


@dataclass(frozen=True)
class RoundRecord:
    """One outer round.

    Attributes:
        root_m: root voxel size s_0 (m).
        round: round number within the size.
        voted: free-space votes were taken.
        leaves: planar leaves.
        flagged: flagged leaves (of this round's vote; 0 without a vote).
        dynamic: returns withheld as dynamic.
        terms: returns in the inner solve.
        gated: fraction of returns in unflagged leaves that the gate rejected.
        rms_m: median surface thickness over leaves (m), before the solve.
        pooled_rms: eq:pooled-rms of the map, before the solve.
        error_before, error_after: graph error of the inner solve.
        iterations: accepted LM iterations.
        update_m, update_deg: largest knot update.
        imu_rms: RMS of whitened IMU residuals after the solve.
        calibrated: E and D were free.
        delta_lb_s: clock offset after the solve (s).
    """

    root_m: float
    round: int
    voted: bool
    leaves: int
    flagged: int
    dynamic: int
    terms: int
    gated: float
    rms_m: float
    pooled_rms: float
    error_before: float
    error_after: float
    iterations: int
    update_m: float
    update_deg: float
    imu_rms: float
    calibrated: bool
    delta_lb_s: float


@dataclass(frozen=True)
class RefinementResult:
    """Output of :func:`refine_planes`.

    Attributes:
        state: refined spline, biases, extrinsic and clock offset.
        rounds: one record per outer round.
        converged: per root size, the stopping rule was met within the allowed rounds.
        excitation_rad2_s: smallest eigenvalue of the integral of w w^T (rad^2/s).
        index: the session's returns that were placed (rows of the session), shape (M,).
        rays: those returns with the refined state.
        pmap: final plane map, without dynamic and misplaced returns; ``leaf`` is over
            ``index``.
        label: per return of the *session*, one of the label constants, shape (N,).
        votes: final free-space votes, against ``vote_map``.
        vote_map: plane map of all placed returns that the final votes were taken on.
        verdict: what the last vote said about each segment (misplaced ones excluded).
        motion: outcome of the motion check, over ``index``.
        misplaced: segments to send back to Chapter 6, shape (J,).
        misplaced_verdict: per misplaced segment, (q_S, leaves held, flagged ones) at
            the vote that found it.
    """

    state: State
    rounds: list[RoundRecord]
    converged: tuple[bool, ...]
    excitation_rad2_s: float
    index: Int64[np.ndarray, " M"]
    rays: Rays
    pmap: PlaneMap
    label: Int8[np.ndarray, " N"]
    votes: Votes
    vote_map: PlaneMap
    verdict: SegmentVerdict
    motion: MotionResult
    misplaced: Bool[np.ndarray, " J"]
    misplaced_verdict: dict[int, tuple[float, int, int]]


def rotation_excitation(imu: ImuSamples, gyro_bias: Float64[np.ndarray, "3"]) -> float:
    """Smallest eigenvalue of the integral of w w^T dt over the session (rad^2/s)."""
    w = imu.gyro - gyro_bias
    dt = float(np.median(np.diff(imu.t_ns))) * 1e-9
    return float(np.linalg.eigvalsh(w.T @ w * dt)[0])


@dataclass(frozen=True)
class Association:
    """Returns against the frozen planes (Association and gating).

    Attributes:
        inlier: in an unflagged leaf and inside both gates, shape (N,).
        outlier: in an unflagged leaf but rejected by a gate, shape (N,).
        sigma2: sigma_n^2 against the leaf's normal (m^2); 1 without a leaf, shape (N,).
    """

    inlier: Bool[np.ndarray, " N"]
    outlier: Bool[np.ndarray, " N"]
    sigma2: Float64[np.ndarray, " N"]


def associate(
    rays: Rays,
    pmap: PlaneMap,
    flagged: Bool[np.ndarray, " V"],
    cfg: AssociationConfig,
    noise: NoiseModel,
) -> Association:
    """Gate every return against the plane of the leaf that contains it: |e| <= 3 sigma_n and
    incidence at most 80 deg; returns in flagged leaves take no part."""
    n = rays.r.shape[0]
    inlier, outlier = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    sigma2 = np.ones(n)
    on = np.flatnonzero(pmap.leaf >= 0)
    on = on[~flagged[pmap.leaf[on]]]
    v = pmap.leaf[on]
    normal, u = pmap.normal[v], rays.u[on]
    s2 = normal_variance(normal, u, rays.r[on], noise)
    e = np.einsum("ni,ni->n", normal, rays.x[on] - pmap.centre[v])
    cos = np.abs(np.einsum("ni,ni->n", normal, u))
    ok = (e * e <= cfg.gate_sigma**2 * s2) & (cos >= math.cos(math.radians(cfg.max_incidence_deg)))
    inlier[on] = ok
    outlier[on] = ~ok
    sigma2[on] = s2
    return Association(inlier, outlier, sigma2)


def huber_weight(pmap: PlaneMap, knee_sigma: float) -> Float64[np.ndarray, " V"]:
    """omega_v = rho'(e_v) of the per-voxel Huber loss (sec:evm-cost).

    The knee c^2 = knee^2 n_v is e_v when every residual is at ``knee_sigma`` sigma; beyond it
    rho(e) = 2 c sqrt(e) - c^2, so rho'(e) = c / sqrt(e). Frozen during an inner solve.
    """
    c2 = knee_sigma**2 * pmap.n
    return np.minimum(1.0, np.sqrt(c2 / np.maximum(pmap.cost, 1e-300)))


def initial_state(tr: Trajectory) -> State:
    """The starting state from a trajectory file (Appendix A)."""
    if tr.bias_t_ns.shape[0] < 2:
        raise ValueError("the starting trajectory needs at least two bias knots")
    dt = int(tr.bias_t_ns[1] - tr.bias_t_ns[0])
    bias = BiasKnots(int(tr.bias_t_ns[0]), dt, tr.bias_gyro.copy(), tr.bias_acc.copy())
    return State(tr.spline, bias, tr.t_bl, tr.delta_lb_ns * 1e-9)


def _imu_inside(data: SessionData, spline: Spline, bias: BiasKnots) -> ImuSamples:
    t = data.imu_t_ns
    b_end = bias.t0_ns + (bias.n_knots - 1) * bias.dt_ns
    keep = (t >= max(spline.t_start_ns, bias.t0_ns)) & (t < spline.t_end_ns) & (t <= b_end)
    if np.count_nonzero(keep) < 2:
        raise ValueError("no IMU samples inside the trajectory")
    return ImuSamples(t[keep], data.gyro[keep], data.acc[keep])


def refine_planes(
    data: SessionData,
    initial: Trajectory,
    segments: Segments,
    cfg: PlaneRefinementConfig,
    tcfg: TrajectoryConfig,
    noise: NoiseModel,
    gravity_m_s2: float = GRAVITY,
    report: Callable[[RoundRecord], None] | None = None,
) -> RefinementResult:
    """Chapter 7 on one session.

    Args:
        data: the ingested session; returns that are not ``usable`` are left out.
        initial: the globally consistent trajectory (any earlier stage's file works).
        segments: Chapter 6 segments; returns of excluded ones are left out.
        cfg: stage parameters.
        tcfg: IMU noise, priors and smoothness.
        noise: sigma_r and sigma_perp.
        gravity_m_s2: g.
        report: called after every outer round.
    """
    state = initial_state(initial)
    imu = _imu_inside(data, state.spline, state.bias)
    priors = priors_from(state)
    excitation = rotation_excitation(imu, state.bias.gyro.mean(axis=0))
    may_calibrate = cfg.calibration.enabled and excitation > cfg.calibration.min_excitation_rad2_s

    # Returns to place. A free clock offset may move times, so keep clear of the ends.
    guard_s = abs(state.delta_lb_s)
    if may_calibrate:
        guard_s += cfg.calibration.end_margin_s
    guard = round(guard_s * 1e9)
    sp0 = state.spline
    seg_all = segments.of(data.t_ns)
    use = data.usable & (data.t_ns >= sp0.t_start_ns + guard) & (data.t_ns < sp0.t_end_ns - guard)
    use &= ~((seg_all >= 0) & segments.excluded[np.maximum(seg_all, 0)])
    index = np.flatnonzero(use).astype(np.int64)
    if index.shape[0] == 0:
        raise ValueError("no usable returns inside the trajectory")
    t, x_l = data.t_ns[index], data.x_l[index].astype(np.float64)
    seg = seg_all[index]
    m = index.shape[0]
    priority = np.random.default_rng([cfg.association.seed, 0]).permutation(m).astype(np.int64)
    ray_index = subsample(
        t,
        x_l,
        sp0.t0_ns,
        sp0.dt_ns,
        cfg.free_space.ray_cell_m,
        np.random.default_rng([cfg.association.seed, 1]),
    )

    dynamic = np.zeros(m, dtype=bool)
    misplaced = np.zeros(segments.n, dtype=bool)
    found: dict[int, tuple[float, int, int]] = {}

    def withheld() -> Bool[np.ndarray, " M"]:
        return (seg >= 0) & misplaced[np.maximum(seg, 0)] if segments.n else np.zeros(m, bool)

    def vote(rays: Rays, root_m: float) -> tuple[PlaneMap, Votes, SegmentVerdict]:
        """Votes on the map of all returns but misplaced ones; repeats if a segment falls."""
        while True:
            out = withheld()
            pmap = build_leaves(rays, ~out, root_m, cfg.voxels, noise)
            rays_in = ray_index[~out[ray_index]]
            votes = free_space_votes(
                pmap, rays, rays_in, cfg.free_space, noise, cfg.voxels.grid_offset_m
            )
            verdict = judge_segments(
                pmap.leaf, seg, votes.flagged, max(segments.n, 1), cfg.free_space
            )
            bad = np.flatnonzero(verdict.misplaced)
            if segments.n == 0 or bad.shape[0] == 0:
                return pmap, votes, verdict
            for j in bad.tolist():
                misplaced[j] = True
                found[j] = (
                    float(verdict.share[j]),
                    int(verdict.held[j]),
                    int(verdict.held_flagged[j]),
                )

    rounds: list[RoundRecord] = []
    converged: list[bool] = []
    for size_i, root_m in enumerate(cfg.voxels.root_m):
        calibrate = may_calibrate and size_i == len(cfg.voxels.root_m) - 1
        done = False
        for rnd in range(cfg.schedule.max_rounds):
            rays = place_returns(state.spline, t, x_l, state.t_bl, state.delta_lb_s)
            voted = rnd % cfg.free_space.every_rounds == 0
            if voted:
                pmap, votes, _ = vote(rays, root_m)
                flagged = votes.flagged
                dynamic = (pmap.leaf >= 0) & flagged[pmap.leaf]
            else:
                pmap = build_leaves(rays, ~(dynamic | withheld()), root_m, cfg.voxels, noise)
                flagged = np.zeros(pmap.n_leaves, dtype=bool)
            if pmap.n_leaves == 0:
                raise ValueError("no planar voxels: plane refinement needs planar surfaces")
            assoc = associate(rays, pmap, flagged, cfg.association, noise)
            k, _ = segment(state.spline, t, state.delta_lb_s)
            keep = limit_groups(pmap.leaf, k, assoc.inlier, priority, cfg.association.max_per_group)
            v = pmap.leaf[keep]
            omega = huber_weight(pmap, cfg.association.huber_knee_sigma)
            terms = PlaneTerms(
                t[keep],
                x_l[keep],
                pmap.normal[v],
                pmap.centre[v],
                np.sqrt(omega[v] / assoc.sigma2[keep]),
            )
            sol = solve_inner(
                state,
                terms,
                imu,
                priors,
                tcfg,
                gravity_m_s2,
                cfg.schedule.lm_iterations,
                calibrate,
            )
            state = sol.state
            n_out = int(np.count_nonzero(assoc.outlier))
            rec = RoundRecord(
                root_m=root_m,
                round=rnd,
                voted=voted,
                leaves=pmap.n_leaves,
                flagged=int(np.count_nonzero(flagged)),
                dynamic=int(np.count_nonzero(dynamic)),
                terms=terms.n,
                gated=n_out / max(n_out + int(np.count_nonzero(assoc.inlier)), 1),
                rms_m=float(np.median(pmap.rms)),
                pooled_rms=pmap.pooled_rms,
                error_before=sol.error_before,
                error_after=sol.error_after,
                iterations=sol.iterations,
                update_m=sol.max_update_m,
                update_deg=sol.max_update_deg,
                imu_rms=sol.imu_rms,
                calibrated=calibrate,
                delta_lb_s=state.delta_lb_s,
            )
            rounds.append(rec)
            if report is not None:
                report(rec)
            if sol.max_update_m < cfg.schedule.stop_m and sol.max_update_deg < (
                cfg.schedule.stop_deg
            ):
                done = True
                break
        converged.append(done)

    # Final placement, votes and labels with the refined state.
    root_m = cfg.voxels.root_m[-1]
    rays = place_returns(state.spline, t, x_l, state.t_bl, state.delta_lb_s)
    vote_map, votes, verdict = vote(rays, root_m)
    dynamic = (vote_map.leaf >= 0) & votes.flagged[vote_map.leaf]
    out = withheld()
    pmap = build_leaves(rays, ~(dynamic | out), root_m, cfg.voxels, noise)
    assoc = associate(rays, pmap, np.zeros(pmap.n_leaves, bool), cfg.association, noise)
    placed = np.full(m, NON_PLANAR, dtype=np.int8)
    placed[assoc.inlier] = PLANAR
    placed[assoc.outlier] = OUTLIER
    placed[dynamic] = DYNAMIC
    placed[out] = MISPLACED
    motion = motion_check(
        rays,
        t,
        placed == NON_PLANAR,
        ray_index[~out[ray_index]],
        cfg.motion,
        cfg.voxels.grid_offset_m,
    )
    placed[motion.moving] = DYNAMIC
    label = np.full(data.t_ns.shape[0], UNUSED, dtype=np.int8)
    label[index] = placed
    return RefinementResult(
        state=state,
        rounds=rounds,
        converged=tuple(converged),
        excitation_rad2_s=excitation,
        index=index,
        rays=rays,
        pmap=pmap,
        label=label,
        votes=votes,
        vote_map=vote_map,
        verdict=verdict,
        motion=motion,
        misplaced=misplaced,
        misplaced_verdict=found,
    )
