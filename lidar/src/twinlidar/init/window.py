"""One window step of the initialiser (sec:window-step).

The window's knots and bias knots are the variables of a small Levenberg-Marquardt
problem in GTSAM. Its factors are ``gtsam.CustomFactor`` objects over the whole
window: one for all point-to-plane residuals (eq:init-residual under a Huber loss)
and one for all IMU residuals (sec:imu-residuals), plus the bias random walk. The
``fixed_knots`` knots just older than the window are constants held inside the
factors, not variables (no marginalisation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64

from twinlidar import _libs
from twinlidar.conventions import so3_exp
from twinlidar.trajectory.config import ImuNoiseConfig
from twinlidar.trajectory.factors import bias_key, imu_sigmas, pose_key
from twinlidar.trajectory.residuals import (
    BiasKnots,
    imu_residuals,
    plane_residual,
)
from twinlidar.trajectory.spline import Spline, evaluate, segment

# --- small pure helpers ---------------------------------------------------------------


def huber_sqrt(
    e: Float64[np.ndarray, " N"], c: float
) -> tuple[Float64[np.ndarray, " N"], Float64[np.ndarray, " N"]]:
    """Residual r with r^2 / 2 = Huber rho(e), and dr/de.

    rho(e) = e^2/2 for |e| <= c, c|e| - c^2/2 beyond; r = sign(e) sqrt(2 c |e| - c^2)
    there, so Gauss-Newton on r minimises the exact Huber cost.
    """
    a = np.abs(e)
    big = a > c
    r = np.where(big, np.sign(e) * np.sqrt(np.maximum(2.0 * c * a - c * c, 0.0)), e)
    dr = np.where(big, c / np.maximum(np.abs(r), 1e-300), 1.0)
    return r, dr


def normal_sigma2(
    x_l: Float64[np.ndarray, "N 3"],
    n_l: Float64[np.ndarray, "N 3"],
    sigma_r_m: float,
    sigma_perp_rad: float,
) -> Float64[np.ndarray, " N"]:
    """sigma_n^2 of eq:normal-variance for returns x_L (m) against normals n_L (unit, L).

    The ray direction is approximated by x_L / |x_L| (origin at L, sec:geometry).
    """
    rng = np.linalg.norm(x_l, axis=1)
    u = x_l / np.maximum(rng, 1e-9)[:, None]
    cos2 = np.clip(np.einsum("ni,ni->n", u, n_l) ** 2, 0.0, 1.0)
    return sigma_r_m**2 * cos2 + (sigma_perp_rad * rng) ** 2 * (1.0 - cos2)


def subsample(
    t_ns: Int64[np.ndarray, " N"],
    x_l: Float32[np.ndarray, "N 3"] | Float64[np.ndarray, "N 3"],
    grid_t0_ns: int,
    dt_ns: int,
    cell_m: float,
    rng: np.random.Generator,
) -> Int64[np.ndarray, " S"]:
    """At most one return per ``cell_m`` voxel (frame L) per knot interval, chosen at random.

    Returns sorted indices into the inputs (sec:window-step, Select points).
    """
    if t_ns.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    interval = (np.asarray(t_ns, dtype=np.int64) - grid_t0_ns) // dt_ns
    ijk = np.floor(np.asarray(x_l, dtype=np.float64) / cell_m).astype(np.int64) + (1 << 15)
    key = (interval << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2]
    perm = rng.permutation(t_ns.shape[0])
    _, first = np.unique(key[perm], return_index=True)
    return np.sort(perm[first])


def integrate_imu(
    r0: Float64[np.ndarray, "3 3"],
    v0: Float64[np.ndarray, "3"],
    p0: Float64[np.ndarray, "3"],
    t0_ns: int,
    imu_t_ns: Int64[np.ndarray, " M"],
    gyro: Float64[np.ndarray, "M 3"],
    acc: Float64[np.ndarray, "M 3"],
    bias_gyro: Float64[np.ndarray, "3"],
    bias_acc: Float64[np.ndarray, "3"],
    gravity_m_s2: float,
    query_ns: Int64[np.ndarray, " Q"],
) -> tuple[Float64[np.ndarray, "Q 3 3"], Float64[np.ndarray, "Q 3"]]:
    """Strapdown integration from (R, v, p) at t0 to the query times (sec:window-step, Predict).

    Each reading is held until the next sample (zero-order hold); before the first
    sample after t0 the last reading at or before t0 is used, and past the last
    sample the last reading is held.

    Returns:
        R_WB and p (m, W) at the sorted query times, shapes (Q, 3, 3), (Q, 3).
    """
    g_w = np.array([0.0, 0.0, -gravity_m_s2])
    t_imu = np.asarray(imu_t_ns, dtype=np.int64)
    q = np.asarray(query_ns, dtype=np.int64)
    t_end = int(q.max()) if q.shape[0] else t0_ns
    j0 = max(int(np.searchsorted(t_imu, t0_ns, side="right")) - 1, 0)
    j1 = int(np.searchsorted(t_imu, t_end, side="right"))
    events = np.unique(np.r_[np.int64(t0_ns), t_imu[j0 + 1 : j1], q])
    events = events[events >= t0_ns]
    r, v, p = r0.copy(), v0.astype(np.float64).copy(), p0.astype(np.float64).copy()
    out_r = np.empty((q.shape[0], 3, 3))
    out_p = np.empty((q.shape[0], 3))
    qi = 0
    t_prev = t0_ns
    for t in events.tolist():
        dt = (t - t_prev) * 1e-9
        if dt > 0.0:
            j = min(
                max(int(np.searchsorted(t_imu, t_prev, side="right")) - 1, 0), t_imu.shape[0] - 1
            )
            w = gyro[j] - bias_gyro
            a_w = r @ (acc[j] - bias_acc) + g_w
            p = p + v * dt + 0.5 * a_w * dt * dt
            v = v + a_w * dt
            r = r @ so3_exp(w * dt)
            t_prev = t
        while qi < q.shape[0] and int(q[qi]) == t:
            out_r[qi], out_p[qi] = r, p
            qi += 1
    return out_r, out_p


# --- window problem -------------------------------------------------------------------


@dataclass(frozen=True)
class WindowSpec:
    """Index ranges of one window solve.

    Attributes:
        lo: first knot held in the factors (window start - fixed_knots).
        free_lo: first free knot (window start).
        hi: last knot (inclusive), free.
        bias_lo: first free bias knot.
        bias_hi: last free bias knot (inclusive).
    """

    lo: int
    free_lo: int
    hi: int
    bias_lo: int
    bias_hi: int


@dataclass(frozen=True)
class PointSet:
    """Associated returns of a window.

    Attributes:
        t_ns: return times (ns), shape (N,).
        x_l: returns in L (m), shape (N, 3).
        normal: plane normals (unit, W), shape (N, 3).
        centre: plane centres (m, W), shape (N, 3).
        sigma: sigma_i of eq:init-residual (m), shape (N,).
    """

    t_ns: Int64[np.ndarray, " N"]
    x_l: Float64[np.ndarray, "N 3"]
    normal: Float64[np.ndarray, "N 3"]
    centre: Float64[np.ndarray, "N 3"]
    sigma: Float64[np.ndarray, " N"]


class KnotStore:
    """Growing knot and bias-knot arrays of the initialiser (mutable working state).

    Knot k is at tau_k = t0_ns + k dt_ns; bias knot l at bias_t0_ns + l bias_dt_ns.
    ``bias0_gyro`` / ``bias0_acc`` are the static-start estimates (sec:static-start) that
    bias knot 0 is tied to, as if they were a knot before it.
    """

    def __init__(
        self,
        t0_ns: int,
        dt_ns: int,
        bias_t0_ns: int,
        bias_dt_ns: int,
        bias0_gyro: Float64[np.ndarray, "3"] | None = None,
        bias0_acc: Float64[np.ndarray, "3"] | None = None,
    ) -> None:
        self.bias0_gyro: Float64[np.ndarray, "3"] = (
            np.zeros(3) if bias0_gyro is None else np.asarray(bias0_gyro, dtype=np.float64)
        )
        self.bias0_acc: Float64[np.ndarray, "3"] = (
            np.zeros(3) if bias0_acc is None else np.asarray(bias0_acc, dtype=np.float64)
        )
        self.t0_ns = t0_ns
        self.dt_ns = dt_ns
        self.bias_t0_ns = bias_t0_ns
        self.bias_dt_ns = bias_dt_ns
        self.r: Float64[np.ndarray, "N 3 3"] = np.zeros((0, 3, 3))
        self.p: Float64[np.ndarray, "N 3"] = np.zeros((0, 3))
        self.bg: Float64[np.ndarray, "L 3"] = np.zeros((0, 3))
        self.ba: Float64[np.ndarray, "L 3"] = np.zeros((0, 3))

    @property
    def n_knots(self) -> int:
        return int(self.r.shape[0])

    def knot_time(self, k: int) -> int:
        return self.t0_ns + k * self.dt_ns

    def append_knots(self, r: Float64[np.ndarray, "K 3 3"], p: Float64[np.ndarray, "K 3"]) -> None:
        self.r = np.concatenate([self.r, r])
        self.p = np.concatenate([self.p, p])

    def truncate(self, n_knots: int) -> None:
        self.r = self.r[:n_knots].copy()
        self.p = self.p[:n_knots].copy()

    def ensure_bias(
        self, t_ns: int, gyro: Float64[np.ndarray, "3"], acc: Float64[np.ndarray, "3"]
    ) -> None:
        """Extend the bias knots (with the given values) so that they cover ``t_ns``."""
        need = (t_ns - self.bias_t0_ns) // self.bias_dt_ns + 2
        extra = int(need) - self.bg.shape[0]
        if extra > 0:
            self.bg = np.concatenate([self.bg, np.tile(gyro, (extra, 1))])
            self.ba = np.concatenate([self.ba, np.tile(acc, (extra, 1))])

    def spline(self, lo: int = 0, hi: int | None = None) -> Spline:
        """Spline of knots lo .. hi (inclusive; default all), on the global grid."""
        h = self.n_knots - 1 if hi is None else hi
        return Spline(self.knot_time(lo), self.dt_ns, self.r[lo : h + 1], self.p[lo : h + 1])

    def bias(self, lo: int = 0, hi: int | None = None) -> BiasKnots:
        h = self.bg.shape[0] - 1 if hi is None else hi
        return BiasKnots(
            self.bias_t0_ns + lo * self.bias_dt_ns,
            self.bias_dt_ns,
            self.bg[lo : h + 1],
            self.ba[lo : h + 1],
        )

    def bias_at(self, t_ns: int) -> tuple[Float64[np.ndarray, "3"], Float64[np.ndarray, "3"]]:
        """Interpolated (gyro, acc) bias at t (held at the ends)."""
        times: Int64[np.ndarray, " L"] = (
            self.bias_t0_ns + np.arange(self.bg.shape[0], dtype=np.int64) * self.bias_dt_ns
        )
        g = np.array([np.interp(t_ns, times, self.bg[:, c]) for c in range(3)])
        a = np.array([np.interp(t_ns, times, self.ba[:, c]) for c in range(3)])
        return g, a


def _gather_poses(values: Any, base: Spline, spec: WindowSpec) -> Spline:  # Any: gtsam.Values
    """The window's knots with the free ones read from ``values`` (fixed ones from ``base``).

    ``values`` holds exactly the free pose knots; ``extractPose3`` returns them in key
    order (R row-major, then t), which is knot order.
    """
    m = np.asarray(_libs.gtsam().utilities.extractPose3(values), dtype=np.float64)
    n_free = spec.hi - spec.free_lo + 1
    if m.shape[0] != n_free:
        raise ValueError(f"expected {n_free} pose knots in the values, got {m.shape[0]}")
    off = spec.free_lo - spec.lo
    r = base.r.copy()
    p = base.p.copy()
    r[off:] = m[:, :9].reshape(-1, 3, 3)
    p[off:] = m[:, 9:]
    return Spline(base.t0_ns, base.dt_ns, r, p)


def _gather_bias(values: Any, spec: WindowSpec, t0_ns: int, dt_ns: int) -> BiasKnots:  # Any
    n = spec.bias_hi - spec.bias_lo + 1
    g = np.empty((n, 3))
    a = np.empty((n, 3))
    for i in range(n):
        b = values.atConstantBias(bias_key(spec.bias_lo + i))
        g[i] = np.asarray(b.gyroscope(), dtype=np.float64)
        a[i] = np.asarray(b.accelerometer(), dtype=np.float64)
    return BiasKnots(t0_ns, dt_ns, g, a)


@dataclass(frozen=True)
class ImuSet:
    """IMU samples of a window: times (ns), gyro (rad/s), acc (m/s^2), shapes (M,), (M, 3)."""

    t_ns: Int64[np.ndarray, " M"]
    gyro: Float64[np.ndarray, "M 3"]
    acc: Float64[np.ndarray, "M 3"]


@dataclass(frozen=True)
class WindowEval:
    """All residuals of a window at one set of values (rows are whitened, loss applied).

    Attributes:
        point_e: normalised point residuals before the loss, shape (N,).
        point_r: Huber residuals, shape (N,).
        point_d: d point_r / d xi of the four knots, shape (N, 4, 6) (empty: no Jacobians).
        point_knots: global knot indices, shape (N, 4).
        imu_r: whitened [gyro; accel] residuals, shape (M, 6).
        imu_d: d imu_r / d xi of the four knots, shape (M, 4, 6, 6).
        imu_db: d imu_r / d bias tangent of the two bias knots, shape (M, 2, 6, 6).
        imu_knots: global knot indices, shape (M, 4).
        imu_bias: global bias knot indices, shape (M, 2).
    """

    point_e: Float64[np.ndarray, " N"]
    point_r: Float64[np.ndarray, " N"]
    point_d: Float64[np.ndarray, "N 4 6"]
    point_knots: Int64[np.ndarray, "N 4"]
    imu_r: Float64[np.ndarray, "M 6"]
    imu_d: Float64[np.ndarray, "M 4 6 6"]
    imu_db: Float64[np.ndarray, "M 2 6 6"]
    imu_knots: Int64[np.ndarray, "M 4"]
    imu_bias: Int64[np.ndarray, "M 2"]


def evaluate_window(
    spline: Spline,
    bias: BiasKnots,
    spec: WindowSpec,
    pts: PointSet,
    imu: ImuSet,
    t_bl: Float64[np.ndarray, "4 4"],
    huber_c: float,
    sigma_g: float,
    sigma_a: float,
    gravity_m_s2: float,
    jacobians: bool,
) -> WindowEval:
    """eq:init-residual (Huber) and the IMU residuals of sec:imu-residuals, vectorised.

    ``spline`` holds knots spec.lo .. spec.hi; ``bias`` the free bias knots.
    """
    pr = plane_residual(
        spline, pts.t_ns, pts.x_l, t_bl, pts.normal, pts.centre, 1.0 / pts.sigma, jacobians
    )
    pr_r, dr = huber_sqrt(pr.e, huber_c)
    pd = pr.d_knots * dr[:, None, None] if jacobians else pr.d_knots
    ir = imu_residuals(spline, bias, imu.t_ns, imu.gyro, imu.acc, gravity_m_s2, jacobians)
    wsig = np.r_[np.full(3, 1.0 / sigma_g), np.full(3, 1.0 / sigma_a)]
    imu_d = ir.d_knots * wsig[None, None, :, None] if jacobians else ir.d_knots
    imu_db = ir.d_bias * wsig[None, None, :, None] if jacobians else ir.d_bias
    return WindowEval(
        point_e=pr.e,
        point_r=pr_r,
        point_d=pd,
        point_knots=pr.knots + spec.lo,
        imu_r=ir.r * wsig,
        imu_d=imu_d,
        imu_db=imu_db,
        imu_knots=ir.knots + spec.lo,
        imu_bias=ir.bias_knots + spec.bias_lo,
    )


class _Evaluator:
    """Evaluates the whole window once per set of values; the per-segment factors read
    their rows from the cached result (GTSAM linearises factors one by one)."""

    def __init__(
        self,
        base: Spline,
        spec: WindowSpec,
        bias_t0_ns: int,
        bias_dt_ns: int,
        pts: PointSet,
        imu: ImuSet,
        t_bl: Float64[np.ndarray, "4 4"],
        huber_c: float,
        sigma_g: float,
        sigma_a: float,
        gravity_m_s2: float,
    ) -> None:
        self.base = base
        self.spec = spec
        self.b0 = bias_t0_ns + spec.bias_lo * bias_dt_ns
        self.bdt = bias_dt_ns
        self.pts = pts
        self.imu = imu
        self.t_bl = t_bl
        self.huber_c = huber_c
        self.sg = sigma_g
        self.sa = sigma_a
        self.g = gravity_m_s2
        # (values fingerprint, has Jacobians, result), replaced as one object so that
        # callbacks from GTSAM's worker threads never see a half-updated cache.
        self._cache: tuple[bytes, bool, WindowEval] | None = None

    def get(self, values: Any, jacobians: bool) -> WindowEval:  # Any: gtsam.Values
        sp = _gather_poses(values, self.base, self.spec)
        bk = _gather_bias(values, self.spec, self.b0, self.bdt)
        key = sp.r.tobytes() + sp.p.tobytes() + bk.gyro.tobytes() + bk.acc.tobytes()
        cache = self._cache
        if cache is not None and cache[0] == key and (cache[1] or not jacobians):
            return cache[2]
        result = evaluate_window(
            sp,
            bk,
            self.spec,
            self.pts,
            self.imu,
            self.t_bl,
            self.huber_c,
            self.sg,
            self.sa,
            self.g,
            jacobians,
        )
        self._cache = (key, jacobians, result)
        return result


def _groups(
    keys: Int64[np.ndarray, "N C"],
) -> list[tuple[Int64[np.ndarray, " C"], Int64[np.ndarray, " n"]]]:
    """Rows sharing the same key tuple: (key tuple, row indices)."""
    if keys.shape[0] == 0:
        return []
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    bounds: Int64[np.ndarray, " G1"] = np.searchsorted(
        inv[order], np.arange(uniq.shape[0] + 1, dtype=np.int64)
    )
    return [(uniq[g], order[bounds[g] : bounds[g + 1]]) for g in range(uniq.shape[0])]


def _point_factor(
    ev: _Evaluator, knots: Int64[np.ndarray, "4"], rows: Int64[np.ndarray, " n"]
) -> Any:
    """eq:init-residual of the window's returns in one segment (Huber, whitened)."""
    gtsam = _libs.gtsam()
    spec = ev.spec
    slots = [i for i in range(4) if int(knots[i]) >= spec.free_lo]
    keys = [pose_key(int(knots[i])) for i in slots]

    def error(_: Any, values: Any, jacobians: Any) -> np.ndarray:  # Any: GTSAM callback
        res = ev.get(values, jacobians is not None)
        if jacobians is not None:
            for f, i in enumerate(slots):
                jacobians[f] = res.point_d[rows, i]
        return res.point_r[rows]

    return gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(rows.shape[0]), keys, error)


def _imu_factor(
    ev: _Evaluator, group: Int64[np.ndarray, "6"], rows: Int64[np.ndarray, " n"]
) -> Any:
    """IMU residuals of the samples sharing one segment and bias interval (whitened)."""
    gtsam = _libs.gtsam()
    spec = ev.spec
    knots, biases = group[:4], group[4:]
    slots = [i for i in range(4) if int(knots[i]) >= spec.free_lo]
    keys = [pose_key(int(knots[i])) for i in slots] + [bias_key(int(b)) for b in biases]

    def error(_: Any, values: Any, jacobians: Any) -> np.ndarray:  # Any: GTSAM callback
        res = ev.get(values, jacobians is not None)
        if jacobians is not None:
            for f, i in enumerate(slots):
                jacobians[f] = res.imu_d[rows, i].reshape(-1, 6)
            for j in range(2):
                jacobians[len(slots) + j] = res.imu_db[rows, j].reshape(-1, 6)
        return res.imu_r[rows].reshape(-1)

    return gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(6 * rows.shape[0]), keys, error)


@dataclass(frozen=True)
class SolveStats:
    """Diagnostics of a window solve at the solution.

    Attributes:
        point_e: normalised point residuals before the loss, shape (N,).
        imu_rms: RMS of the whitened IMU residuals.
        degeneracy: smallest eigenvalue of the position block of the point
            information at the window's middle knot (1/m^2).
        iterations: LM iterations.
    """

    point_e: Float64[np.ndarray, " N"]
    imu_rms: float
    degeneracy: float
    iterations: int


def solve_window(
    store: KnotStore,
    spec: WindowSpec,
    pts: PointSet,
    imu: ImuSet,
    t_bl: Float64[np.ndarray, "4 4"],
    noise: ImuNoiseConfig,
    dt_imu_s: float,
    huber_c: float,
    max_iterations: int,
    gravity_m_s2: float,
) -> SolveStats:
    """Levenberg-Marquardt over the window (sec:window-step, Solve); updates ``store``.

    Args:
        store: knots and bias knots; free ones are overwritten with the solution.
        spec: index ranges.
        pts: associated returns (their segments lie within [lo+1, hi-2]).
        imu: IMU samples (segments within [lo+1, hi-2], bias knots within range).
        t_bl: extrinsic T_BL.
        noise: IMU noise densities (sec:imu-residuals).
        dt_imu_s: IMU sample interval (s).
        huber_c: Huber threshold in units of sigma_i.
        max_iterations: LM iteration limit.
        gravity_m_s2: g.
    """
    gtsam = _libs.gtsam()
    base = store.spline(spec.lo, spec.hi)
    sg, sa = imu_sigmas(noise, dt_imu_s)
    ev = _Evaluator(
        base,
        spec,
        store.bias_t0_ns,
        store.bias_dt_ns,
        pts,
        imu,
        t_bl,
        huber_c,
        sg,
        sa,
        gravity_m_s2,
    )
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    for k in range(spec.free_lo, spec.hi + 1):
        values.insert(pose_key(k), gtsam.Pose3(gtsam.Rot3(store.r[k]), store.p[k]))
    for b in range(spec.bias_lo, spec.bias_hi + 1):
        values.insert(bias_key(b), gtsam.imuBias.ConstantBias(store.ba[b], store.bg[b]))

    # Group rows by the keys they touch (one factor per segment / bias interval).
    shape = ev.get(values, False)
    for knots, rows in _groups(shape.point_knots):
        graph.add(_point_factor(ev, knots, rows))
    for group, rows in _groups(np.c_[shape.imu_knots, shape.imu_bias]):
        graph.add(_imu_factor(ev, group, rows))
    # Bias random walk (sec:imu-residuals), tied to the last bias knot before the window,
    # or for bias knot 0 to the static-start biases with the same sigma (sec:static-start);
    # without it a degenerate direction trades acceleration bias for motion along it.
    s = math.sqrt(store.bias_dt_ns * 1e-9)
    rw = gtsam.noiseModel.Diagonal.Sigmas(
        np.r_[np.full(3, noise.acc_bias_walk * s), np.full(3, noise.gyro_bias_walk * s)]
    )
    for b in range(spec.bias_lo, spec.bias_hi):
        graph.add(
            gtsam.BetweenFactorConstantBias(
                bias_key(b), bias_key(b + 1), gtsam.imuBias.ConstantBias(), rw
            )
        )
    if spec.bias_lo > 0:
        prev = gtsam.imuBias.ConstantBias(store.ba[spec.bias_lo - 1], store.bg[spec.bias_lo - 1])
    else:
        prev = gtsam.imuBias.ConstantBias(store.bias0_acc, store.bias0_gyro)
    graph.add(gtsam.PriorFactorConstantBias(bias_key(spec.bias_lo), prev, rw))

    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(max_iterations)
    opt = gtsam.LevenbergMarquardtOptimizer(graph, values, params)
    result = opt.optimize()

    sol = _gather_poses(result, base, spec)
    store.r[spec.free_lo : spec.hi + 1] = sol.r[spec.free_lo - spec.lo :]
    store.p[spec.free_lo : spec.hi + 1] = sol.p[spec.free_lo - spec.lo :]
    bk = _gather_bias(
        result, spec, store.bias_t0_ns + spec.bias_lo * store.bias_dt_ns, store.bias_dt_ns
    )
    store.bg[spec.bias_lo : spec.bias_hi + 1] = bk.gyro
    store.ba[spec.bias_lo : spec.bias_hi + 1] = bk.acc

    final = ev.get(result, True)
    degeneracy = 0.0
    if pts.t_ns.shape[0]:
        mid = (spec.free_lo + spec.hi) // 2
        jp = np.zeros((final.point_d.shape[0], 3))
        for i in range(4):
            on = final.point_knots[:, i] == mid
            jp[on] = final.point_d[on, i, 3:]
        degeneracy = float(np.linalg.eigvalsh(jp.T @ jp)[0])
    imu_rms = float(np.sqrt(np.mean(final.imu_r**2))) if imu.t_ns.shape[0] else 0.0
    return SolveStats(final.point_e, imu_rms, degeneracy, int(opt.iterations()))


def associate(
    spline: Spline,
    t_ns: Int64[np.ndarray, " N"],
    x_l: Float64[np.ndarray, "N 3"],
    t_bl: Float64[np.ndarray, "4 4"],
    planes: Any,  # VoxelMap (Any avoids an import cycle in type checking only)
    gate_m: float,
    sigma_r_m: float,
    sigma_perp_rad: float,
    sigma_map_m: float,
) -> tuple[Bool[np.ndarray, " N"], PointSet]:
    """sec:window-step, Associate: plane, residual, sigma_i and gate for each return.

    Returns:
        The accepted mask over the inputs, and the accepted returns' point set.
    """
    st = evaluate(spline, t_ns)
    r_bl, p_bl = t_bl[:3, :3], t_bl[:3, 3]
    q = x_l @ r_bl.T + p_bl
    x_w = np.einsum("nij,nj->ni", st.r, q) + st.p
    ok, normal, centre = planes.planes_at(x_w)
    res = np.einsum("ni,ni->n", normal, x_w - centre)
    acc = ok & (np.abs(res) < gate_m)
    n_l = np.einsum("ji,nj->ni", r_bl, np.einsum("nji,nj->ni", st.r[acc], normal[acc]))
    s2 = normal_sigma2(x_l[acc], n_l, sigma_r_m, sigma_perp_rad) + sigma_map_m**2
    return acc, PointSet(t_ns[acc], x_l[acc], normal[acc], centre[acc], np.sqrt(s2))


def segments_of(store: KnotStore, t_ns: Int64[np.ndarray, " N"]) -> Int64[np.ndarray, " N"]:
    """Spline segment of each time on the store's grid."""
    return segment(store.spline(), t_ns)[0]
