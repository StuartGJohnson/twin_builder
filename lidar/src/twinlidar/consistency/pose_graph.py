"""Robust segment pose graph (sec:pose-graph).

Unknowns are the anchors T_WS_j. Odometry edges link consecutive segments; loop
hypotheses link overlapping ones, several competing hypotheses per pair allowed. The
cost is solved by graduated non-convexity with the truncated least squares loss
(GTSAM's GncOptimizer); odometry edges at trusted cuts and the gauge prior are known
inliers. GTSAM's inlier threshold barcSq applies to the factor error
0.5 ||r||^2_Omega, so the spec's c^2 on ||r||^2_Omega becomes barcSq = c^2 / 2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar import _libs
from twinlidar.consistency.config import GraphConfig, OdometryEdgeConfig
from twinlidar.conventions import se3_inverse, se3_log
from twinlidar.trajectory.config import PriorsConfig
from twinlidar.trajectory.factors import gauge_prior

_S = ord("s") << 56  # key of anchor j: S(j)


def anchor_key(j: int) -> int:
    return _S | j


@dataclass(frozen=True)
class Edges:
    """Edges of the segment graph, odometry first.

    Attributes:
        i, j: segment indices (T_Si_Sj measured), shape (E,).
        z: measured relative poses Z_ij, shape (E, 4, 4).
        info: information matrices, [phi; rho] right perturbation, shape (E, 6, 6).
        odometry: the edge links consecutive segments by the initial relative pose.
        trusted: a known inlier (odometry edge at a trusted cut).
        group: hypothesis group id (competing hypotheses for one pair share it; -1 for
            odometry edges), shape (E,).
    """

    i: Int64[np.ndarray, " E"]
    j: Int64[np.ndarray, " E"]
    z: Float64[np.ndarray, "E 4 4"]
    info: Float64[np.ndarray, "E 6 6"]
    odometry: Bool[np.ndarray, " E"]
    trusted: Bool[np.ndarray, " E"]
    group: Int64[np.ndarray, " E"]

    @property
    def n(self) -> int:
        return int(self.i.shape[0])

    def subset(self, keep: Bool[np.ndarray, " E"]) -> Edges:
        return Edges(
            self.i[keep],
            self.j[keep],
            self.z[keep],
            self.info[keep],
            self.odometry[keep],
            self.trusted[keep],
            self.group[keep],
        )

    @staticmethod
    def concat(a: Edges, b: Edges) -> Edges:
        return Edges(
            np.r_[a.i, b.i],
            np.r_[a.j, b.j],
            np.concatenate([a.z, b.z]),
            np.concatenate([a.info, b.info]),
            np.r_[a.odometry, b.odometry],
            np.r_[a.trusted, b.trusted],
            np.r_[a.group, b.group],
        )


def odometry_edges(
    t_ws: Float64[np.ndarray, "J 4 4"],
    anchor_ns: Int64[np.ndarray, " J"],
    suspect_cut: Bool[np.ndarray, " J"],
    cfg: OdometryEdgeConfig,
) -> Edges:
    """Z_{j,j+1} = T_WSj^(0)^-1 T_WSj+1^(0) with Sigma_odo scaled by Delta T / 2 s, and by
    ``suspect_scale`` at a suspect cut (Odometry edges)."""
    n = int(t_ws.shape[0]) - 1
    z = se3_inverse(t_ws[:-1]) @ t_ws[1:]
    dt = (anchor_ns[1:] - anchor_ns[:-1]) * 1e-9
    var = np.r_[np.full(3, math.radians(cfg.sigma_rot_deg) ** 2), np.full(3, cfg.sigma_pos_m**2)]
    scale = dt / cfg.reference_s * np.where(suspect_cut[:-1], cfg.suspect_scale, 1.0)
    info = np.zeros((n, 6, 6))
    info[:, range(6), range(6)] = 1.0 / (var[None, :] * scale[:, None])
    idx = np.arange(n, dtype=np.int64)
    trusted: Bool[np.ndarray, " E"] = np.logical_not(np.asarray(suspect_cut[:-1], dtype=bool))
    group: Int64[np.ndarray, " E"] = np.full(n, -1, dtype=np.int64)
    return Edges(
        idx,
        idx + 1,
        z,
        info,
        np.ones(n, dtype=bool),
        trusted,
        group,
    )


def edge_residuals(t_ws: Float64[np.ndarray, "J 4 4"], edges: Edges) -> Float64[np.ndarray, " E"]:
    """Normalised residual sqrt(r^T Omega r), r = Log(Z^-1 T_WSi^-1 T_WSj) (sec:pose-graph)."""
    rel = se3_inverse(edges.z) @ se3_inverse(t_ws[edges.i]) @ t_ws[edges.j]
    r = se3_log(rel)
    return np.sqrt(np.maximum(np.einsum("ei,eij,ej->e", r, edges.info, r), 0.0))


@dataclass(frozen=True)
class GraphSolution:
    """Solved anchors and per-edge outcome.

    Attributes:
        t_ws: anchor poses, shape (J, 4, 4).
        weights: GNC weight of each edge (1 inlier, 0 outlier), shape (E,).
        residual: normalised residual of each edge at the solution, shape (E,).
    """

    t_ws: Float64[np.ndarray, "J 4 4"]
    weights: Float64[np.ndarray, " E"]
    residual: Float64[np.ndarray, " E"]

    def inliers(self) -> Bool[np.ndarray, " E"]:
        return self.weights > 0.5


def solve_graph(
    t_ws0: Float64[np.ndarray, "J 4 4"],
    edges: Edges,
    cfg: GraphConfig,
    priors: PriorsConfig,
    robust: bool = True,
) -> GraphSolution:
    """Solve the segment pose graph from the initial anchors (sec:pose-graph).

    Args:
        t_ws0: initial anchors T_WS^(0) (also the linearisation start), shape (J, 4, 4).
        edges: odometry and loop edges.
        cfg: TLS threshold.
        priors: gauge prior sigmas (eq:gauge-prior), applied to S_1.
        robust: GNC with TLS (default); False solves plain least squares over all
            edges (used to check that GNC changes nothing when every edge is correct).
    """
    gtsam = _libs.gtsam()
    graph = gtsam.NonlinearFactorGraph()
    graph.add(gauge_prior(t_ws0[0], priors, anchor_key(0)))
    for e in range(edges.n):
        model = gtsam.noiseModel.Gaussian.Information(0.5 * (edges.info[e] + edges.info[e].T))
        graph.add(
            gtsam.BetweenFactorPose3(
                anchor_key(int(edges.i[e])),
                anchor_key(int(edges.j[e])),
                gtsam.Pose3(edges.z[e]),
                model,
            )
        )
    values = gtsam.Values()
    for j in range(t_ws0.shape[0]):
        values.insert(anchor_key(j), gtsam.Pose3(t_ws0[j]))
    lm = gtsam.LevenbergMarquardtParams()
    if robust:
        params = gtsam.GncLMParams(lm)
        params.setLossType(gtsam.GncLossType.TLS)
        known = [0] + [1 + e for e in range(edges.n) if edges.trusted[e]]
        params.setKnownInliers(known)
        opt = gtsam.GncLMOptimizer(graph, values, params)
        opt.setInlierCostThresholds(0.5 * cfg.tls_c2)  # same for every factor
        result = opt.optimize()
        weights = np.asarray(opt.getWeights(), dtype=np.float64)[1:]
    else:
        result = gtsam.LevenbergMarquardtOptimizer(graph, values, lm).optimize()
        weights = np.ones(edges.n)
    t_ws = np.asarray(gtsam.utilities.extractPose3(result), dtype=np.float64)
    out = np.tile(np.eye(4), (t_ws.shape[0], 1, 1))
    out[:, :3, :3] = t_ws[:, :9].reshape(-1, 3, 3)
    out[:, :3, 3] = t_ws[:, 9:]
    return GraphSolution(out, weights, edge_residuals(out, edges))
