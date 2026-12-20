"""Sliding-window lidar-inertial odometry of the initialiser (spec Chapter 5).

Static start (sec:static-start), then window steps (sec:window-step) with the
quality records of sec:window-quality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64

from twinlidar.conventions import rotation_between, so3_log
from twinlidar.init.config import InitConfig, QualityConfig
from twinlidar.init.voxel_map import VoxelMap
from twinlidar.init.window import (
    ImuSet,
    KnotStore,
    WindowSpec,
    associate,
    integrate_imu,
    solve_window,
    subsample,
)
from twinlidar.trajectory.config import TrajectoryConfig
from twinlidar.trajectory.spline import evaluate


@dataclass(frozen=True)
class SessionData:
    """The ingested session as the initialiser sees it.

    Attributes:
        t_ns: return times (ns), sorted, shape (N,).
        x_l: returns (m, L), shape (N, 3).
        usable: returns not masked as sensor-fixed, shape (N,).
        imu_t_ns: IMU times (ns), sorted, shape (M,).
        gyro: angular velocity (rad/s, B), shape (M, 3).
        acc: specific force (m/s^2, B), shape (M, 3).
        t_bl: extrinsic T_BL.
        static_t0_ns: start of the static interval (ns).
        static_t1_ns: end of the static interval (ns).
        static_found: a static interval was detected (else the first second is used).
    """

    t_ns: Int64[np.ndarray, " N"]
    x_l: Float32[np.ndarray, "N 3"]
    usable: Bool[np.ndarray, " N"]
    imu_t_ns: Int64[np.ndarray, " M"]
    gyro: Float64[np.ndarray, "M 3"]
    acc: Float64[np.ndarray, "M 3"]
    t_bl: Float64[np.ndarray, "4 4"]
    static_t0_ns: int
    static_t1_ns: int
    static_found: bool

    @property
    def t_first_ns(self) -> int:
        """First sample of the session (either stream)."""
        return int(min(self.t_ns[0], self.imu_t_ns[0]))

    @property
    def t_last_ns(self) -> int:
        return int(max(self.t_ns[-1], self.imu_t_ns[-1]))


@dataclass(frozen=True)
class StaticInit:
    """sec:static-start estimates: b_g, b_a (B) and R_0 (zero yaw); p_0 = 0, v = 0."""

    gyro_bias: Float64[np.ndarray, "3"]
    acc_bias: Float64[np.ndarray, "3"]
    r0: Float64[np.ndarray, "3 3"]


def static_init(data: SessionData, gravity_m_s2: float) -> StaticInit:
    """Biases and initial rotation from the mean readings of the static interval."""
    sel = (data.imu_t_ns >= data.static_t0_ns) & (data.imu_t_ns <= data.static_t1_ns)
    if not np.any(sel):
        raise ValueError("no IMU samples in the static interval")
    bg = data.gyro[sel].mean(axis=0)
    ma = data.acc[sel].mean(axis=0)
    norm = float(np.linalg.norm(ma))
    ba = ma - gravity_m_s2 * ma / norm
    return StaticInit(bg, ba, rotation_between(ma, np.array([0.0, 0.0, 1.0])))


@dataclass(frozen=True)
class WindowRecord:
    """Quality of one window step (sec:window-quality).

    Attributes:
        step: step index.
        t0_ns, t1_ns: the step's new interval [t0, t1) (ns).
        n_selected: subsampled returns of the window (last round).
        n_inliers: associated and accepted returns (last round).
        inlier_fraction: n_inliers / n_selected.
        point_rms: RMS of normalised point residuals (accepted returns, before the loss).
        imu_rms: RMS of whitened IMU residuals.
        degeneracy: smallest eigenvalue of the position block of the point information at
            the window's middle knot (1/m^2).
        jump_m: largest predicted-to-solved position change of the new knots (m).
        jump_deg: largest predicted-to-solved rotation change of the new knots (deg).
        masked_fraction: fraction of the interval's returns masked as sensor-fixed.
        iterations: LM iterations, summed over rounds.
    """

    step: int
    t0_ns: int
    t1_ns: int
    n_selected: int
    n_inliers: int
    inlier_fraction: float
    point_rms: float
    imu_rms: float
    degeneracy: float
    jump_m: float
    jump_deg: float
    masked_fraction: float
    iterations: int


def suspect_flags(
    records: list[WindowRecord], q: QualityConfig
) -> tuple[Float64[np.ndarray, " W"], Bool[np.ndarray, " W"]]:
    """Degeneracy ratios (to the session median) and suspect flags (sec:window-quality)."""
    deg = np.array([r.degeneracy for r in records])
    med = float(np.median(deg)) if deg.shape[0] else 0.0
    ratio = deg / med if med > 0.0 else np.zeros_like(deg)
    suspect = np.array(
        [
            r.inlier_fraction < q.min_inlier_fraction
            or r.point_rms > q.max_point_rms
            or ratio[i] < q.min_degeneracy_ratio
            or r.jump_m > q.max_jump_m
            or r.jump_deg > q.max_jump_deg
            for i, r in enumerate(records)
        ],
        dtype=bool,
    )
    return ratio, suspect


@dataclass(frozen=True)
class OdometryResult:
    """Initialiser output: knots, bias knots, window records and the voxel map."""

    store: KnotStore
    records: list[WindowRecord]
    voxel_map: VoxelMap
    static: StaticInit
    first_step_knot: int


def _world(
    store: KnotStore, t_ns: Int64[np.ndarray, " N"], x_l: np.ndarray, t_bl: np.ndarray
) -> Float64[np.ndarray, "N 3"]:
    st = evaluate(store.spline(), t_ns)
    q = np.asarray(x_l, dtype=np.float64) @ t_bl[:3, :3].T + t_bl[:3, 3]
    return np.einsum("nij,nj->ni", st.r, q) + st.p


def _slice(t_ns: Int64[np.ndarray, " N"], t0: int, t1: int) -> slice:
    """Index range of sorted times in [t0, t1)."""
    return slice(int(np.searchsorted(t_ns, t0)), int(np.searchsorted(t_ns, t1)))


class Odometry:
    """Sequential window steps over a session. Supports re-running from a step."""

    def __init__(
        self,
        data: SessionData,
        cfg: InitConfig,
        tcfg: TrajectoryConfig,
        gravity_m_s2: float,
    ) -> None:
        self.data = data
        self.cfg = cfg
        self.tcfg = tcfg
        self.g = gravity_m_s2
        self.dt_ns = round(tcfg.knots.dt_s * 1e9)
        self.n_step = round(cfg.window.step_s / tcfg.knots.dt_s)
        self.n_window = round(cfg.window.length_s / tcfg.knots.dt_s)
        self.dt_imu_s = float(np.median(np.diff(data.imu_t_ns))) * 1e-9
        self.static = static_init(data, gravity_m_s2)
        # sec:knots: tau_1 is the first sample of the session.
        t0 = data.t_first_ns - self.dt_ns
        self.t0_ns = t0
        static_end = max(data.static_t1_ns, data.t_first_ns)
        k0 = math.ceil((static_end - t0) / self.dt_ns) + 1
        self.k0 = max(k0, cfg.window.fixed_knots + 3)

    # -- state construction ----------------------------------------------------------

    def _fresh_store(self) -> KnotStore:
        store = KnotStore(
            self.t0_ns,
            self.dt_ns,
            self.data.t_first_ns,
            round(self.tcfg.knots.bias_dt_s * 1e9),
            self.static.gyro_bias,
            self.static.acc_bias,
        )
        n = self.k0 + 1
        store.append_knots(np.broadcast_to(self.static.r0, (n, 3, 3)).copy(), np.zeros((n, 3)))
        store.ensure_bias(store.knot_time(self.k0), self.static.gyro_bias, self.static.acc_bias)
        return store

    def step_knot(self, step: int) -> int:
        """K: the last knot before step ``step`` adds its knots."""
        return self.k0 + self.n_step * step

    def n_steps(self) -> int:
        """Steps until the spline's defined interval covers the last sample."""
        t_end0 = self.t0_ns + (self.k0 - 1) * self.dt_ns
        span = self.data.t_last_ns + 1 - t_end0
        return max(math.ceil(span / (self.n_step * self.dt_ns)), 0)

    def _selected(self, step: int, store: KnotStore) -> Int64[np.ndarray, " S"]:
        """Subsampled usable returns of step ``step``'s new interval (indices into data).

        Step -1 is the static interval [tau_1, tau_{K0-1}), placed at (R_0, 0).
        """
        if step >= 0:
            k = self.step_knot(step)
            t_a, t_b = store.knot_time(k - 1), store.knot_time(k + self.n_step - 1)
        else:
            t_a, t_b = self.data.t_first_ns, store.knot_time(self.k0 - 1)
        sl = _slice(self.data.t_ns, t_a, t_b)
        idx: Int64[np.ndarray, " S"] = np.arange(sl.start, sl.stop, dtype=np.int64)
        idx = idx[self.data.usable[idx]]
        rng = np.random.default_rng([self.cfg.window.seed, step + 1])  # step >= -1
        pick = subsample(
            self.data.t_ns[idx],
            self.data.x_l[idx],
            self.t0_ns,
            self.dt_ns,
            self.cfg.window.subsample_m,
            rng,
        )
        return idx[pick]

    def _insert(self, vmap: VoxelMap, store: KnotStore, t0: int, t1: int) -> None:
        sl = _slice(self.data.t_ns, t0, t1)
        use = self.data.usable[sl]
        t = self.data.t_ns[sl][use]
        if t.shape[0]:
            vmap.insert(_world(store, t, self.data.x_l[sl][use], self.data.t_bl))

    # -- main loop -----------------------------------------------------------------------

    def run(
        self,
        start_step: int = 0,
        previous: OdometryResult | None = None,
    ) -> OdometryResult:
        """Run window steps from ``start_step`` (re-using ``previous`` before it)."""
        if previous is None or start_step == 0:
            store = self._fresh_store()
            records: list[WindowRecord] = []
            start_step = 0
        else:
            store = previous.store
            store.truncate(self.step_knot(start_step) + 1)
            records = [r for r in previous.records if r.step < start_step]
        vmap = VoxelMap(self.cfg.map)
        # The map as it was before the start step: the static interval's returns at
        # (R_0, 0) and every earlier interval at the current spline.
        self._insert(
            vmap, store, self.data.t_first_ns, store.knot_time(self.step_knot(start_step) - 1)
        )
        # The window's selections: the static interval's (step -1) and earlier steps'.
        sel_parts = [self._selected(s, store) for s in range(max(start_step - 4, -1), start_step)]
        selected = np.concatenate(sel_parts) if sel_parts else np.zeros(0, dtype=np.int64)
        for step in range(start_step, self.n_steps()):
            rec, selected = self._step(step, store, vmap, selected)
            records.append(rec)
        return OdometryResult(store, records, vmap, self.static, self.k0)

    def _step(
        self,
        step: int,
        store: KnotStore,
        vmap: VoxelMap,
        selected: Int64[np.ndarray, " S"],
    ) -> tuple[WindowRecord, Int64[np.ndarray, " S"]]:
        d = self.data
        w = self.cfg.window
        k = self.step_knot(step)
        t_a = store.knot_time(k - 1)
        new_knots = np.arange(k + 1, k + 1 + self.n_step)
        t_b = store.knot_time(k + self.n_step - 1)

        # 1. Predict.
        st = evaluate(store.spline(), np.array([t_a - 1], dtype=np.int64))
        bg, ba = store.bias_at(t_a)
        r_pred, p_pred = integrate_imu(
            st.r[0],
            st.v[0],
            st.p[0],
            t_a,
            d.imu_t_ns,
            d.gyro,
            d.acc,
            bg,
            ba,
            self.g,
            store.t0_ns + new_knots * store.dt_ns,
        )
        store.append_knots(r_pred, p_pred)
        store.ensure_bias(t_b, bg, ba)

        # 2. Select points; the window keeps the selections of its intervals.
        hi = k + self.n_step
        free_lo = max(w.fixed_knots, hi - self.n_window + 1)
        lo = free_lo - w.fixed_knots
        t_lo = store.knot_time(free_lo - 2)
        selected = np.concatenate([selected, self._selected(step, store)])
        selected = selected[d.t_ns[selected] >= t_lo]
        t_sel = d.t_ns[selected]
        x_sel = d.x_l[selected].astype(np.float64)

        isl = _slice(d.imu_t_ns, max(t_lo, d.imu_t_ns[0]), t_b)
        imu = ImuSet(d.imu_t_ns[isl], d.gyro[isl], d.acc[isl])
        if imu.t_ns.shape[0]:
            bl = (imu.t_ns - store.bias_t0_ns) // store.bias_dt_ns
            b_lo, b_hi = int(bl.min()), int(bl.max()) + 1
        else:
            b_lo = int((t_a - store.bias_t0_ns) // store.bias_dt_ns)
            b_hi = b_lo + 1
        spec = WindowSpec(lo, free_lo, hi, b_lo, b_hi)

        # 3-5. Associate and solve, three rounds.
        iterations = 0
        n_acc = 0
        stats = None
        for rnd in range(w.rounds):
            gate = w.gate_first_m if rnd == 0 else w.gate_m
            acc_mask, pts = associate(
                store.spline(),
                t_sel,
                x_sel,
                d.t_bl,
                vmap,
                gate,
                w.sigma_r_m,
                w.sigma_perp_rad,
                w.sigma_map_m,
            )
            n_acc = int(np.count_nonzero(acc_mask))
            stats = solve_window(
                store,
                spec,
                pts,
                imu,
                d.t_bl,
                self.tcfg.imu_noise,
                self.dt_imu_s,
                w.huber_c,
                w.lm_max_iterations,
                self.g,
            )
            iterations += stats.iterations
        assert stats is not None

        # Jump between predicted and solved new knots.
        dp = np.linalg.norm(store.p[new_knots] - p_pred, axis=1)
        dr = np.linalg.norm(so3_log(np.swapaxes(r_pred, 1, 2) @ store.r[new_knots]), axis=1)

        # 6. Insert all of the interval's returns.
        self._insert(vmap, store, t_a, t_b)

        sl = _slice(d.t_ns, t_a, t_b)
        n_int = sl.stop - sl.start
        masked = 1.0 - float(np.count_nonzero(d.usable[sl])) / n_int if n_int else 0.0
        n_sel = int(t_sel.shape[0])
        e = stats.point_e
        rec = WindowRecord(
            step=step,
            t0_ns=t_a,
            t1_ns=t_b,
            n_selected=n_sel,
            n_inliers=n_acc,
            inlier_fraction=n_acc / n_sel if n_sel else 0.0,
            point_rms=float(np.sqrt(np.mean(e * e))) if e.shape[0] else 0.0,
            imu_rms=stats.imu_rms,
            degeneracy=stats.degeneracy,
            jump_m=float(dp.max()),
            jump_deg=math.degrees(float(dr.max())),
            masked_fraction=masked,
            iterations=iterations,
        )
        return rec, selected


def with_usable(data: SessionData, usable: Bool[np.ndarray, " N"]) -> SessionData:
    """The session with a new sensor-fixed mask (for the re-run of sec:body-pass2)."""
    return replace(data, usable=usable)
