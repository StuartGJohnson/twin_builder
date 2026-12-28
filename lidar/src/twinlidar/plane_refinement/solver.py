"""Inner solve: Levenberg-Marquardt on eq:plane-refinement-objective with planes frozen.

Keys as in Appendix A: ``X(k)`` pose knots, ``B(l)`` bias knots, ``E`` = T_BL and ``D`` =
delta_LB. The prior factors are GTSAM's own. The terms with many residuals (returns, IMU
samples, knot smoothness) are linearised here for the whole session at once and added to
GTSAM's normal equations: a ``gtsam.CustomFactor`` would do the same through a Python
callback per factor, each of which copies all values, and took most of the stage's time.

SplinePointPlaneFactor: the residuals of every (voxel, interval) group of one knot interval
touch the same keys and simply add up, so :func:`plane_blocks` returns one J^T J, J^T r per
interval (sec:grouping).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar import _libs
from twinlidar.conventions import se3_from_rt, so3_log
from twinlidar.plane_refinement.residuals import (
    PlaneTerms,
    plane_blocks,
)
from twinlidar.trajectory.config import TrajectoryConfig
from twinlidar.trajectory.factors import (
    CLOCK_KEY,
    EXTRINSIC_KEY,
    add_bias_random_walk,
    bias_from_values,
    bias_key,
    clock_offset_prior,
    extrinsic_prior,
    gauge_prior,
    imu_sigmas,
    insert_bias,
    insert_spline,
    pose_key,
    spline_from_values,
)
from twinlidar.trajectory.fit import ImuSamples
from twinlidar.trajectory.residuals import (
    BiasKnots,
    imu_residuals,
    knot_smoothness_residual,
)
from twinlidar.trajectory.spline import Spline


@dataclass(frozen=True)
class State:
    """The estimated state Theta.

    Attributes:
        spline: pose knots of T_WB.
        bias: IMU bias knots.
        t_bl: extrinsic T_BL.
        delta_lb_s: clock offset delta_LB (s), eq:clock-offset.
    """

    spline: Spline
    bias: BiasKnots
    t_bl: Float64[np.ndarray, "4 4"]
    delta_lb_s: float


@dataclass(frozen=True)
class Priors:
    """Prior means that stay fixed over the whole stage.

    Attributes:
        t_wb0: pose of knot 0 (its position and yaw are the gauge, eq:gauge-prior).
        t_bl: nominal extrinsic (sec:extrinsic).
        bias_gyro0: gyro bias knot 0 is tied to (rad/s, B), shape (3,).
        bias_acc0: accelerometer bias knot 0 is tied to (m/s^2, B), shape (3,).
    """

    t_wb0: Float64[np.ndarray, "4 4"]
    t_bl: Float64[np.ndarray, "4 4"]
    bias_gyro0: Float64[np.ndarray, "3"]
    bias_acc0: Float64[np.ndarray, "3"]


@dataclass(frozen=True)
class SolveResult:
    """Outcome of one inner solve.

    Attributes:
        state: the new state.
        error_before: graph error (half the sum of squared whitened residuals) at the start.
        error_after: graph error at the solution.
        iterations: accepted Levenberg-Marquardt iterations.
        max_update_m: largest knot position change (m).
        max_update_deg: largest knot rotation change (deg).
        imu_rms: RMS of the whitened IMU residuals at the solution.
    """

    state: State
    error_before: float
    error_after: float
    iterations: int
    max_update_m: float
    max_update_deg: float
    imu_rms: float


_DIM = 6  # every variable is stored with 6 columns; D uses the first and pads the rest


@dataclass(frozen=True)
class _Quadratic:
    """Sum over g of (1/2) |J_g x + r_g|^2, each term over the same number of variables.

    Attributes:
        variables: ascending variable indices of each term, shape (G, B).
        m: [J r]^T [J r] with 6 columns per variable, shape (G, 6B + 1, 6B + 1).
    """

    variables: Int64[np.ndarray, "G B"]
    m: Float64[np.ndarray, "G C1 C1"]

    @property
    def error(self) -> float:
        return 0.5 * float(self.m[:, -1, -1].sum())


def _normal_blocks(
    j: Float64[np.ndarray, "N R C"], r: Float64[np.ndarray, "N R"]
) -> Float64[np.ndarray, "N C1 C1"]:
    jr = np.concatenate([j, r[:, :, None]], axis=2)
    return np.swapaxes(jr, 1, 2) @ jr


@dataclass(frozen=True)
class Free:
    """Sensor parameters that a solve may change (sec:plane-refinement-schedule, step 4)."""

    extrinsic: bool = False
    clock_offset: bool = False


class Problem:
    """The objective of one inner solve. Variables: pose knots, bias knots, then E and D if
    they are free."""

    def __init__(
        self,
        start: State,
        terms: PlaneTerms,
        imu: ImuSamples,
        priors: Priors,
        tcfg: TrajectoryConfig,
        gravity_m_s2: float,
        free: Free,
    ) -> None:
        gtsam = _libs.gtsam()
        self.start = start
        self.terms = terms
        self.imu = imu
        self.g = gravity_m_s2
        self.free = free
        sg, sa = imu_sigmas(tcfg.imu_noise, float(np.median(np.diff(imu.t_ns))) * 1e-9)
        self.w_imu: Float64[np.ndarray, "6"] = np.r_[np.full(3, 1.0 / sg), np.full(3, 1.0 / sa)]
        dt2 = (start.spline.dt_ns * 1e-9) ** 2
        self.w_smooth: Float64[np.ndarray, "6"] = np.r_[
            np.full(3, 1.0 / (tcfg.fit.smooth_rot_sigma_rad_s2 * dt2)),
            np.full(3, 1.0 / (tcfg.fit.smooth_acc_sigma_m_s2 * dt2)),
        ]
        n_k, n_b = start.spline.n_knots, start.bias.n_knots
        self.keys: list[int] = [pose_key(k) for k in range(n_k)]
        self.keys += [bias_key(b) for b in range(n_b)]
        self.native = gtsam.NonlinearFactorGraph()  # factors GTSAM linearises itself
        add_bias_random_walk(self.native, start.bias, tcfg.imu_noise)
        s = math.sqrt(start.bias.dt_ns * 1e-9)
        noise = tcfg.imu_noise
        self.native.add(
            gtsam.PriorFactorConstantBias(
                bias_key(0),
                gtsam.imuBias.ConstantBias(priors.bias_acc0, priors.bias_gyro0),
                gtsam.noiseModel.Diagonal.Sigmas(
                    np.r_[np.full(3, noise.acc_bias_walk * s), np.full(3, noise.gyro_bias_walk * s)]
                ),
            )
        )
        self.native.add(gauge_prior(priors.t_wb0, tcfg.priors))
        if free.extrinsic:
            self.keys.append(EXTRINSIC_KEY)
            self.native.add(extrinsic_prior(priors.t_bl, tcfg.priors))
        if free.clock_offset:
            self.keys.append(CLOCK_KEY)
            self.native.add(clock_offset_prior(tcfg.priors))

    def values(self) -> Any:  # Any: gtsam.Values
        gtsam = _libs.gtsam()
        values = gtsam.Values()
        insert_spline(values, self.start.spline)
        insert_bias(values, self.start.bias)
        if self.free.extrinsic:
            values.insert(EXTRINSIC_KEY, gtsam.Pose3(self.start.t_bl))
        if self.free.clock_offset:
            values.insert(CLOCK_KEY, np.array([self.start.delta_lb_s]))
        return values

    def state(self, values: Any) -> State:  # Any: gtsam.Values
        s = self.start
        t_bl, delta = s.t_bl, s.delta_lb_s
        if self.free.extrinsic:
            t_bl = np.asarray(values.atPose3(EXTRINSIC_KEY).matrix(), dtype=np.float64)
        if self.free.clock_offset:
            delta = float(values.atVector(CLOCK_KEY)[0])
        return State(
            spline_from_values(values, s.spline), bias_from_values(values, s.bias), t_bl, delta
        )

    def quadratics(self, s: State) -> list[_Quadratic]:
        """Returns, IMU samples and knot smoothness, linearised at ``s``."""
        return [self._returns(s), *self._imu(s), self._smoothness(s.spline)]

    def _returns(self, s: State) -> _Quadratic:
        """eq:p2plane, one term per knot interval that holds returns."""
        free_any = self.free.extrinsic or self.free.clock_offset
        blocks = plane_blocks(s.spline, self.terms, s.t_bl, s.delta_lb_s, free_any)
        k = np.flatnonzero(np.trace(blocks, axis1=1, axis2=2) != 0.0)
        blocks = blocks[k]
        variables = k[:, None] + np.arange(-1, 3)
        if free_any:
            # Columns: knots 0..23, E 24..29, D 30, residual 31. Keep the free ones; D fills
            # the first of its _DIM columns and the rest stay 0.
            use, at = [np.arange(24)], [np.arange(24)]
            width = 24
            sensor: list[int] = []
            if self.free.extrinsic:
                use.append(np.arange(24, 30))
                at.append(np.arange(width, width + 6))
                width += _DIM
                sensor.append(self.keys.index(EXTRINSIC_KEY))
            if self.free.clock_offset:
                use.append(np.array([30]))
                at.append(np.array([width]))
                width += _DIM
                sensor.append(self.keys.index(CLOCK_KEY))
            src = np.concatenate([*use, np.array([31])])
            dst = np.concatenate([*at, np.array([width])])
            padded = np.zeros((k.shape[0], width + 1, width + 1))
            padded[:, dst[:, None], dst] = blocks[:, src[:, None], src]
            blocks = padded
            variables = np.c_[variables, np.tile(np.array(sensor), (k.shape[0], 1))]
        return _Quadratic(variables.astype(np.int64), blocks)

    def _imu(self, s: State) -> list[_Quadratic]:
        """eq:gyro-residual and eq:acc-residual, summed per (knot, bias) interval."""
        ir = imu_residuals(s.spline, s.bias, self.imu.t_ns, self.imu.gyro, self.imu.acc, self.g)
        n, n_k = ir.r.shape[0], s.spline.n_knots
        w = self.w_imu[None, :, None]
        out: list[_Quadratic] = []
        for a in range(0, n, 20_000):  # bounds the memory of long sessions
            i = slice(a, min(a + 20_000, n))
            j = np.concatenate(
                [ir.d_knots[i, b] for b in range(4)] + [ir.d_bias[i, b] for b in range(2)], axis=2
            )
            m = _normal_blocks(j * w, ir.r[i] * self.w_imu)
            variables = np.c_[ir.knots[i], ir.bias_knots[i] + n_k].astype(np.int64)
            first = np.flatnonzero(np.r_[True, np.any(variables[1:] != variables[:-1], axis=1)])
            out.append(_Quadratic(variables[first], np.add.reduceat(m, first, axis=0)))
        return out

    def _smoothness(self, sp: Spline) -> _Quadratic:
        """eq:knot-smooth, one term per three consecutive knots."""
        idx = np.arange(sp.n_knots - 2)[:, None] + np.arange(3)[None, :]
        sm = knot_smoothness_residual(sp.r[idx], sp.p[idx])
        j = np.concatenate([sm.d_knots[:, b] for b in range(3)], axis=2)
        w = self.w_smooth
        return _Quadratic(idx.astype(np.int64), _normal_blocks(j * w[None, :, None], sm.r * w))

    def dim(self, variable: int) -> int:
        return 1 if self.keys[variable] == CLOCK_KEY else _DIM

    def error(self, values: Any, quadratics: list[_Quadratic]) -> float:  # Any: gtsam.Values
        return sum(q.error for q in quadratics) + float(self.native.error(values))

    def step(
        self,
        values: Any,  # Any: gtsam.Values
        quadratics: list[_Quadratic],
        damping: float,
    ) -> Any:  # Any: gtsam.VectorValues
        """Solution of the damped normal equations (H + damping I) delta = -g.

        The factorisation is SciPy's sparse LU, not GTSAM's elimination: GTSAM's Cholesky
        rejects a pivot that is small relative to its neighbours as "indeterminate", and the
        gauge prior (eq:gauge-prior) produces one whenever the body is tilted and few
        returns touch knot 0, because its 1e-6 rad yaw then spreads over two body axes.
        """
        gtsam = _libs.gtsam()
        n = len(self.keys)
        blocks = [np.tile(damping * np.eye(_DIM), (n, 1, 1))]
        rows = [np.arange(n, dtype=np.int64)]
        cols = [np.arange(n, dtype=np.int64)]
        grad = np.zeros((n, _DIM))
        for q in quadratics:
            nb = q.variables.shape[1]
            for a in range(nb):
                sa = slice(_DIM * a, _DIM * a + _DIM)
                np.add.at(grad, q.variables[:, a], q.m[:, sa, -1])
                for b in range(nb):
                    rows.append(q.variables[:, a])
                    cols.append(q.variables[:, b])
                    blocks.append(q.m[:, sa, _DIM * b : _DIM * b + _DIM])
        block = np.concatenate(blocks)
        at = np.arange(_DIM)
        i = _DIM * np.concatenate(rows)[:, None, None] + at[None, :, None]
        j = _DIM * np.concatenate(cols)[:, None, None] + at[None, None, :]
        i, j = np.broadcast_to(i, block.shape), np.broadcast_to(j, block.shape)

        # Rows (row, column, value) with 1-based indices. The columns are those of the keys
        # that the native factors touch, ascending, and then b.
        native = np.asarray(self.native.linearize(values).sparseJacobian_())
        if native.shape[0] == 3:
            native = native.T
        size = sum(self.dim(v) for v in range(n))
        index = {key: v for v, key in enumerate(self.keys)}
        touched = [index[key] for key in sorted(self.native.keyVector())]
        column = np.array([_DIM * v + a for v in touched for a in range(self.dim(v))])
        ri = native[:, 0].astype(np.int64) - 1
        ci = np.r_[column, size][native[:, 1].astype(np.int64) - 1]
        jac = _sparse((native[:, 2], (ri, ci)), (int(ri.max()) + 1, size + 1))
        ab = (jac.T @ jac).tocsc()

        full = _sparse((block.ravel(), (i.ravel(), j.ravel())), (_DIM * n, _DIM * n))
        h = full[:size, :size] + ab[:size, :size]  # drops the padding of D, the last variable
        rhs = -grad.ravel()[:size] + ab[:size, size].toarray().ravel()
        delta = _solve_symmetric(h, rhs)
        out = gtsam.VectorValues()
        for v, key in enumerate(self.keys):
            out.insert(key, delta[_DIM * v : _DIM * v + self.dim(v)])
        return out


def _sparse(entries: Any, shape: tuple[int, int]) -> Any:  # Any: SciPy has no usable stubs
    """Compressed sparse matrix; repeated entries add up."""
    return _libs.sparse().csc_matrix(entries, shape=shape)


def _solve_symmetric(
    h: Any,  # Any: SciPy sparse matrix
    rhs: Float64[np.ndarray, " S"],
) -> Float64[np.ndarray, " S"]:
    """h x = rhs for a sparse positive definite h."""
    lu = _libs.sparse_linalg().splu(
        h.tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    x = np.asarray(lu.solve(rhs), dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("the normal equations of plane refinement are singular")
    return x


def solve_inner(
    state: State,
    terms: PlaneTerms,
    imu: ImuSamples,
    priors: Priors,
    tcfg: TrajectoryConfig,
    gravity_m_s2: float,
    max_iterations: int,
    free: Free,
) -> SolveResult:
    """Levenberg-Marquardt on eq:plane-refinement-objective with planes frozen.

    Terms: eq:p2plane; the IMU residuals (sec:imu-residuals); the bias random walk, with
    bias knot 0 tied to its prior as in sec:static-start; the gauge prior; and the weak knot
    smoothness prior of eq:knot-smooth, which only matters where neither returns nor IMU
    samples constrain a knot. With ``free``, E and D are free under their priors
    (sec:extrinsic, sec:clock-model). The damping starts at 1e-5 and moves by factors of 10,
    GTSAM's defaults.

    Args:
        state: starting state.
        terms: frozen planes and their returns.
        imu: IMU samples inside the spline's and the bias knots' intervals, sorted.
        priors: fixed prior means.
        tcfg: IMU noise, prior sigmas and smoothness sigmas.
        gravity_m_s2: g.
        max_iterations: LM iterations.
        free: which of E and D to free.
    """
    problem = Problem(state, terms, imu, priors, tcfg, gravity_m_s2, free)
    values = problem.values()
    current = state
    quadratics = problem.quadratics(state)
    before = error = problem.error(values, quadratics)
    damping, iterations = 1e-5, 0
    while iterations < max_iterations and damping < 1e5:
        trial = values.retract(problem.step(values, quadratics, damping))
        trial_state = problem.state(trial)
        trial_quadratics = problem.quadratics(trial_state)
        trial_error = problem.error(trial, trial_quadratics)
        if not trial_error <= error * (1.0 + 1e-12):  # rounding, when started at the optimum
            damping *= 10.0
            continue
        gain = error - trial_error
        values, current, quadratics, error = trial, trial_state, trial_quadratics, trial_error
        damping *= 0.1
        iterations += 1
        if gain <= 1e-5 * error:  # GTSAM's default relative tolerance
            break
    if iterations == 0:
        raise RuntimeError("plane refinement: no Levenberg-Marquardt step lowers the cost")
    sp = state.spline
    d_p = np.linalg.norm(current.spline.p - sp.p, axis=1)
    d_r = np.linalg.norm(so3_log(np.swapaxes(sp.r, 1, 2) @ current.spline.r), axis=1)
    n_imu = 6 * imu.t_ns.shape[0]
    imu_error = sum(q.error for q in quadratics[1:-1])
    return SolveResult(
        current,
        before,
        error,
        iterations,
        float(d_p.max()),
        math.degrees(float(d_r.max())),
        math.sqrt(2.0 * imu_error / n_imu),
    )


def priors_from(state: State) -> Priors:
    """The stage's fixed prior means, from its starting state."""
    sp = state.spline
    return Priors(
        se3_from_rt(sp.r[0], sp.p[0]), state.t_bl, state.bias.gyro[0].copy(), state.bias.acc[0]
    )
