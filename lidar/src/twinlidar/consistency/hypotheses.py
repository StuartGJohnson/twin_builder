"""Overlap candidates and pairwise hypotheses (sec:hypotheses).

Candidates are non-adjacent segment pairs whose occupied 0.5 m voxels overlap, either as
placed by the initial anchors or after expanding each footprint by 1 m. Each candidate
is registered locally by GICP from the initial relative pose; when that fails the
acceptance test, or the initial pose is untrusted, the gravity-aware 4-DoF search
(with the widened retry) proposes up to three distinct solutions, each refined by GICP.
Accepted registrations become loop hypotheses with the scaled GICP Hessian as
information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar.consistency.config import ConsistencyConfig, OverlapConfig
from twinlidar.consistency.global_search import FeatureCloud, feature_cloud, search_4dof
from twinlidar.consistency.pose_graph import Edges
from twinlidar.consistency.registration import (
    GicpCloud,
    Registration,
    edge_information,
    gicp,
    prepare_cloud,
)
from twinlidar.consistency.segments import Segment
from twinlidar.conventions import se3_inverse, se3_log
from twinlidar.init.voxel_map import voxel_keys

_BITS = 21


def _dilate(keys: Int64[np.ndarray, " V"], steps: int) -> Int64[np.ndarray, " W"]:
    """Voxel keys expanded by ``steps`` voxels in every direction (cube)."""
    if steps <= 0 or keys.shape[0] == 0:
        return keys
    r = np.arange(-steps, steps + 1)
    off = np.stack(np.meshgrid(r, r, r, indexing="ij"), axis=-1).reshape(-1, 3)
    mask = (1 << _BITS) - 1
    i, j, k = (keys >> (2 * _BITS)) & mask, (keys >> _BITS) & mask, keys & mask
    out = (
        ((i[:, None] + off[None, :, 0]) << (2 * _BITS))
        | ((j[:, None] + off[None, :, 1]) << _BITS)
        | (k[:, None] + off[None, :, 2])
    )
    return np.unique(out.ravel())


def occupancy(
    segments: list[Segment], t_ws: Float64[np.ndarray, "J 4 4"], voxel_m: float
) -> list[np.ndarray]:
    """Occupied voxels O_j of each segment cloud placed with the anchors (sorted keys)."""
    out: list[np.ndarray] = []
    for s, t in zip(segments, t_ws, strict=True):
        x = s.x_s.astype(np.float64) @ t[:3, :3].T + t[:3, 3]
        out.append(np.unique(voxel_keys(x, voxel_m)) if x.shape[0] else np.zeros(0, np.int64))
    return out


def _ratio(a: np.ndarray, b: np.ndarray) -> float:
    m = min(a.shape[0], b.shape[0])
    return np.intersect1d(a, b, assume_unique=True).shape[0] / m if m else 0.0


def candidate_pairs(occ: list[np.ndarray], cfg: OverlapConfig) -> list[tuple[int, int, float]]:
    """Non-adjacent pairs (i, j), i < j - 1, with overlap ratio > ``min_ratio``, as placed
    or after expanding every footprint by ``margin_m`` [I: same ratio on the expanded
    sets]. Returns (i, j, ratio as placed)."""
    steps = math.ceil(cfg.margin_m / cfg.voxel_m)
    wide = [_dilate(o, steps) for o in occ]
    out: list[tuple[int, int, float]] = []
    for i in range(len(occ)):
        for j in range(i + 2, len(occ)):
            r = _ratio(occ[i], occ[j])
            if r > cfg.min_ratio or _ratio(wide[i], wide[j]) > cfg.min_ratio:
                out.append((i, j, r))
    return out


@dataclass(frozen=True)
class Hypothesis:
    """An accepted relative-pose hypothesis Z_ij ~ T_SiSj with its provenance.

    Attributes:
        i, j: segment indices (i < j).
        z: T_SiSj, shape (4, 4).
        info: information ([phi; rho], right perturbation), shape (6, 6).
        source: "local", "global" or "widened".
        reg: the GICP result.
    """

    i: int
    j: int
    z: Float64[np.ndarray, "4 4"]
    info: Float64[np.ndarray, "6 6"]
    source: str
    reg: Registration


@dataclass
class PairLog:
    """What was tried for one candidate pair (for the report)."""

    i: int
    j: int
    overlap: float
    local_accepted: bool = False
    global_run: bool = False
    widened_run: bool = False
    hypotheses: int = 0
    notes: list[str] = field(default_factory=list[str])


def _distinct(
    a: Float64[np.ndarray, "4 4"], b: Float64[np.ndarray, "4 4"], yaw_deg: float, dist_m: float
) -> bool:
    d = se3_log(se3_inverse(a) @ b)
    return bool(
        np.degrees(np.linalg.norm(d[:3])) > yaw_deg or np.linalg.norm(a[:3, 3] - b[:3, 3]) > dist_m
    )


@dataclass(frozen=True)
class SegmentClouds:
    """Per-segment clouds for registration: GICP (frame S) and FPFH (frame G).

    G is the gravity-aligned frame with world axes and origin at the anchor, so
    T_GS = (R_WS, 0) (sec:hypotheses).
    """

    gicp: list[GicpCloud]
    features: list[FeatureCloud]
    r_ws: Float64[np.ndarray, "J 3 3"]

    def t_gs(self, j: int) -> Float64[np.ndarray, "4 4"]:
        m = np.eye(4)
        m[:3, :3] = self.r_ws[j]
        return m


def segment_clouds(segments: list[Segment], cfg: ConsistencyConfig) -> SegmentClouds:
    rc = cfg.registration
    g = [
        prepare_cloud(s.x_s, rc.local_voxel_m, rc.gicp_neighbours, cfg.overlap.voxel_m)
        for s in segments
    ]
    r_ws = np.stack([s.t_ws[:3, :3] for s in segments])
    f = [
        feature_cloud(s.x_s.astype(np.float64) @ r.T, rc.global_voxel_m, cfg.global_search)
        for s, r in zip(segments, r_ws, strict=True)
    ]
    return SegmentClouds(g, f, r_ws)


def hypotheses_for_pair(
    i: int,
    j: int,
    clouds: SegmentClouds,
    init_t_ij: Float64[np.ndarray, "4 4"],
    untrusted: bool,
    cfg: ConsistencyConfig,
    log: PairLog,
) -> list[Hypothesis]:
    """Accepted hypotheses for the pair (sec:hypotheses), distinct from one another."""
    rc, gc = cfg.registration, cfg.global_search
    found: list[Hypothesis] = []

    def add(reg: Registration, source: str) -> bool:
        """Keep an accepted registration unless it duplicates one already kept."""
        if not reg.accepted:
            return False
        if all(_distinct(reg.t_ts, h.z, gc.distinct_yaw_deg, gc.distinct_m) for h in found):
            found.append(Hypothesis(i, j, reg.t_ts, edge_information(reg, rc), source, reg))
        return True

    local = gicp(clouds.gicp[i], clouds.gicp[j], init_t_ij, rc)
    log.local_accepted = local.accepted
    add(local, "local")
    if local.accepted and not untrusted:
        log.hypotheses = len(found)
        return found
    rng = np.random.default_rng([gc.seed, i, j])
    t_gs_i, t_gs_j = clouds.t_gs(i), clouds.t_gs(j)
    # The 4-DoF search, then the widened retry if no 4-DoF solution passes acceptance.
    for widened in (False, True):
        log.global_run = True
        log.widened_run = log.widened_run or widened
        passed = False
        sols = search_4dof(clouds.features[j], clouds.features[i], gc, rng, widened=widened)
        for sol in sols:
            # T_SiSj = T_SiGi T_GiGj T_GjSj
            t_ij = se3_inverse(t_gs_i) @ sol.matrix() @ t_gs_j
            reg = gicp(clouds.gicp[i], clouds.gicp[j], t_ij, rc)
            passed = add(reg, "widened" if widened else "global") or passed
        if passed:
            break
    log.hypotheses = len(found)
    return found


def hypothesis_edges(hyps: list[Hypothesis]) -> Edges:
    """Loop edges from hypotheses; competing hypotheses of one pair share a group id."""
    if not hyps:
        z = np.zeros((0, 4, 4))
        e = np.zeros(0, dtype=np.int64)
        return Edges(e, e, z, np.zeros((0, 6, 6)), np.zeros(0, bool), np.zeros(0, bool), e)
    pairs = {(h.i, h.j) for h in hyps}
    gid = {p: g for g, p in enumerate(sorted(pairs))}
    return Edges(
        np.array([h.i for h in hyps], dtype=np.int64),
        np.array([h.j for h in hyps], dtype=np.int64),
        np.stack([h.z for h in hyps]),
        np.stack([h.info for h in hyps]),
        np.zeros(len(hyps), dtype=bool),
        np.zeros(len(hyps), dtype=bool),
        np.array([gid[(h.i, h.j)] for h in hyps], dtype=np.int64),
    )


def untrusted_pairs(untrusted: Bool[np.ndarray, " J"], i: int, j: int) -> bool:
    """Either segment adjacent to a suspect cut (sec:hypotheses)."""
    return bool(untrusted[i] or untrusted[j])
