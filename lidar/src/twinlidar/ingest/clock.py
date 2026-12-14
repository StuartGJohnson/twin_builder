"""Hardware-to-host clock map, spec sec:hw-clock (eq:clock-map, eq:clock-lp).

Each message has a hardware stamp h_k (header) and a receive time r_k (bag log
time, host clock), with r_k = a h_k + b + d_k and delays d_k >= 0. The map is the
lower envelope of the points (h_k, r_k).

The affine case of eq:clock-lp has two unknowns. Its objective
sum_k (r_k - a h_k - b) is minimised, under the constraints, by the line that
supports the lower convex hull at h = mean(h): for a fixed slope a the best
offset is b(a) = min_k (r_k - a h_k), and g(a) = a mean(h) + b(a) is concave with
subgradient mean(h) - h_{k*(a)}. Bisection on that subgradient finds the optimum
in vectorised passes with no LP solver, to float64 precision.

When the envelope drifts (scale not constant), the continuous piecewise-linear
variant over ``window_s`` windows is solved as a sparse LP with HiGHS.

All times are int64 nanoseconds; internal arithmetic uses float64 nanoseconds
relative to the first message, exact up to ~104 days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64

from twinlidar import _libs


class ClockFitError(RuntimeError):
    """The clock map cannot be fitted (too few messages, degenerate stamps)."""


@dataclass(frozen=True)
class ClockPiece:
    """One continuous piece of the clock map: piecewise linear in hardware time.

    Attributes:
        recv_start_ns: receive time of the first message fitted in this piece.
        recv_end_ns: receive time of the last message fitted in this piece.
        knots_hw_ns: hardware times of the knots, increasing, shape (K,), K >= 2.
        knots_host_ns: host times at the knots, shape (K,).
    """

    recv_start_ns: int
    recv_end_ns: int
    knots_hw_ns: Int64[np.ndarray, " K"]
    knots_host_ns: Int64[np.ndarray, " K"]

    def _segment(self, h: Int64[np.ndarray, " N"]) -> Int64[np.ndarray, " N"]:
        k = self.knots_hw_ns.shape[0]
        return np.clip(np.searchsorted(self.knots_hw_ns, h, side="right") - 1, 0, k - 2)

    def slopes(self, h: Int64[np.ndarray, " N"]) -> Float64[np.ndarray, " N"]:
        """Local scale a (host s per hardware s) at hardware times ``h`` (ns)."""
        seg = self._segment(h)
        dh = (self.knots_hw_ns[seg + 1] - self.knots_hw_ns[seg]).astype(np.float64)
        dt = (self.knots_host_ns[seg + 1] - self.knots_host_ns[seg]).astype(np.float64)
        return dt / dh

    def apply(self, h: Int64[np.ndarray, " N"]) -> Int64[np.ndarray, " N"]:
        """Map hardware times (ns) to host times (ns); linear extrapolation at the ends."""
        seg = self._segment(h)
        rel = (h - self.knots_hw_ns[seg]).astype(np.float64)
        return self.knots_host_ns[seg] + np.rint(rel * self.slopes(h)).astype(np.int64)


@dataclass(frozen=True)
class ClockMap:
    """The session's clock map: pieces separated by clock resets.

    A message belongs to a piece under which its transport delay (receive time
    minus mapped time) is plausible, between ``min_delay_ns`` and ``max_delay_ns``.
    Receive time alone cannot decide: a message stamped before a reset can
    arrive after the first message stamped after it. A piece qualifies only for
    stamps within its fitted hardware span widened by ``span_margin_ns``, so no
    piece is applied beyond its own data. Several plausible pieces whose mapped
    times agree within ``agree_ns`` are one clock epoch; the one with the
    smallest delay is used. Plausible pieces that disagree are different
    epochs, and the message is ambiguous (sec:hw-clock).
    """

    pieces: tuple[ClockPiece, ...]
    min_delay_ns: int
    max_delay_ns: int
    agree_ns: int
    span_margin_ns: int

    def assign(
        self, h: Int64[np.ndarray, " N"], recv_ns: Int64[np.ndarray, " N"]
    ) -> Int64[np.ndarray, " N"]:
        """Piece index of each message, or -1 when no piece is plausible or it is ambiguous.

        Args:
            h: hardware stamps (ns), shape (N,).
            recv_ns: receive times (ns, host clock), shape (N,).
        """
        mapped = np.stack([p.apply(h) for p in self.pieces])  # (P, N)
        delay = recv_ns[None, :] - mapped
        lo_hw = np.array([p.knots_hw_ns[0] for p in self.pieces], dtype=np.int64)[:, None]
        hi_hw = np.array([p.knots_hw_ns[-1] for p in self.pieces], dtype=np.int64)[:, None]
        in_span = (h[None, :] >= lo_hw - self.span_margin_ns) & (
            h[None, :] <= hi_hw + self.span_margin_ns
        )
        ok = in_span & (delay >= self.min_delay_ns) & (delay <= self.max_delay_ns)
        big = np.iinfo(np.int64).max
        idx = np.argmin(np.where(ok, delay, big), axis=0).astype(np.int64)
        hi = np.where(ok, mapped, np.iinfo(np.int64).min).max(axis=0)
        lo = np.where(ok, mapped, big).min(axis=0)
        none = ~ok.any(axis=0)
        ambiguous = ~none & (hi - lo > self.agree_ns)
        idx[none | ambiguous] = -1
        return idx

    def _assigned(
        self, h: Int64[np.ndarray, " N"], recv_ns: Int64[np.ndarray, " N"]
    ) -> Int64[np.ndarray, " N"]:
        idx = self.assign(h, recv_ns)
        bad = np.flatnonzero(idx < 0)
        if bad.shape[0]:
            raise ClockFitError(
                f"{bad.shape[0]} messages fit no clock piece (or more than one), first at "
                f"index {bad[0]}: drop them with assign() before mapping"
            )
        return idx

    def apply(
        self, h: Int64[np.ndarray, " N"], recv_ns: Int64[np.ndarray, " N"]
    ) -> Int64[np.ndarray, " N"]:
        """Host times (ns) of messages with hardware stamps ``h`` and receive times ``recv_ns``.

        Raises:
            ClockFitError: a message fits no piece, or more than one.
        """
        idx = self._assigned(h, recv_ns)
        out = np.empty_like(h)
        for i, piece in enumerate(self.pieces):
            sel = idx == i
            out[sel] = piece.apply(h[sel])
        return out

    def slopes(
        self, h: Int64[np.ndarray, " N"], recv_ns: Int64[np.ndarray, " N"]
    ) -> Float64[np.ndarray, " N"]:
        """Local scale a at each message, used to map per-point offsets (sec:hw-clock)."""
        idx = self._assigned(h, recv_ns)
        out = np.empty(h.shape, dtype=np.float64)
        for i, piece in enumerate(self.pieces):
            sel = idx == i
            out[sel] = piece.slopes(h[sel])
        return out


@dataclass(frozen=True)
class EnvelopeStats:
    """Transport-delay statistics r_k - map(h_k) of one stream (s)."""

    count: int
    median_s: float
    p95_s: float
    max_s: float
    min_s: float
    drift_s: float  # largest minimum residual over any probe window


def split_pieces(
    h: Int64[np.ndarray, " N"], reset_jump_ns: int, reorder_max_ns: int
) -> list[tuple[int, int]]:
    """Split a message sequence at clock resets (sec:hw-clock, Checks).

    A reset is a forward jump of h by more than ``reset_jump_ns`` or a backward
    step of more than ``reorder_max_ns``. Smaller backward steps are not resets:
    a stalled message overtaken by later ones arrives out of hardware order but
    on the same clock.

    Returns:
        ``(start, stop)`` index ranges (stop exclusive), in message order.
    """
    dh = np.diff(h)
    cuts = np.flatnonzero((dh > reset_jump_ns) | (dh < -reorder_max_ns)) + 1
    bounds = [0, *cuts.tolist(), int(h.shape[0])]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def group_epochs(
    h: Int64[np.ndarray, " N"],
    r: Int64[np.ndarray, " N"],
    reset_jump_ns: int,
    reorder_max_ns: int,
    max_delay_ns: int,
) -> list[Int64[np.ndarray, " M"]]:
    """Join the runs between stamp jumps into clock epochs (sec:hw-clock).

    A glitch cuts good data into runs; "the piece continues across it" means the
    runs on either side belong together. A run continues an earlier epoch when
    its first stamp follows that epoch's last stamp without a reset (a step
    within ``-reorder_max_ns .. reset_jump_ns``) and the receive-time step agrees
    with the hardware step at the session scale within ``max_delay_ns``. The
    scale is the affine fit (eq:clock-lp) of the longest run; of several
    epochs that qualify, the most recently extended one is taken.

    Args:
        h: hardware stamps (ns) in message order, shape (N,).
        r: receive times (ns, host clock), shape (N,).

    Returns:
        Message indices of each epoch, in order of the epochs' first messages.
    """
    runs = split_pieces(h, reset_jump_ns, reorder_max_ns)
    fittable = [(b - a, a, b) for a, b in runs if int(h[a:b].max()) > int(h[a:b].min())]
    if not fittable:
        return [np.arange(a, b, dtype=np.int64) for a, b in runs]
    _, a0, b0 = max(fittable)
    scale = fit_affine_envelope(h[a0:b0], r[a0:b0])[0]
    members: list[list[tuple[int, int]]] = []
    last: list[int] = []  # index of each epoch's last message
    for a, b in runs:
        best = -1
        for e, k in enumerate(last):
            dh = int(h[a]) - int(h[k])
            if not -reorder_max_ns <= dh <= reset_jump_ns:
                continue
            if abs((int(r[a]) - int(r[k])) - scale * dh) > max_delay_ns:
                continue
            if best < 0 or int(r[k]) > int(r[last[best]]):
                best = e
        if best < 0:
            members.append([(a, b)])
            last.append(b - 1)
        else:
            members[best].append((a, b))
            last[best] = b - 1
    return [np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in m]) for m in members]


def is_persistent(
    h: Int64[np.ndarray, " N"],
    r: Int64[np.ndarray, " N"],
    min_piece_hw_ns: int,
    line_tol_ns: int,
) -> bool:
    """Whether a run of messages between stamp jumps is a clock piece, not a glitch.

    sec:hw-clock: the stamps must continue consistently, on one line within
    ``line_tol_ns``, for at least ``min_piece_hw_ns`` of hardware time. The run
    must span that long, and its first ``min_piece_hw_ns`` must lie on one line:
    the median residual above their own affine envelope (eq:clock-lp) is at most
    ``line_tol_ns``. Only the first stretch is tested, since a long run may
    drift off one line legitimately (then it is fitted piecewise); the median,
    since transport delays scatter single messages above the line.

    Args:
        h: hardware stamps (ns) of the run, shape (N,).
        r: receive times (ns, host clock), shape (N,).
    """
    if h.shape[0] < 2 or int(h.max()) - int(h.min()) < min_piece_hw_ns:
        return False
    head = np.flatnonzero((h >= h[0]) & (h - h[0] <= min_piece_hw_ns))
    hh, rh = h[head], r[head]
    if hh.shape[0] < 2 or int(hh.max()) == int(hh.min()):
        return False
    piece = affine_piece(hh, rh)
    return float(np.median(rh - piece.apply(hh))) <= line_tol_ns


def fit_affine_envelope(
    h: Int64[np.ndarray, " N"], r: Int64[np.ndarray, " N"]
) -> tuple[float, int, int]:
    """Exact solution of the affine eq:clock-lp.

    Args:
        h: hardware stamps (ns), shape (N,), N >= 2, not all equal.
        r: receive times (ns), shape (N,).

    Returns:
        ``(a, h_ref_ns, t_ref_ns)`` with the map t = t_ref + a (h - h_ref).
    """
    if h.shape[0] < 2:
        raise ClockFitError("need at least two messages to fit the clock map")
    h0 = int(h[0])
    r0 = int(r[0])
    x = (h - h0).astype(np.float64)
    y = (r - r0).astype(np.float64)
    if float(np.ptp(x)) <= 0.0:
        raise ClockFitError("hardware stamps do not advance")
    x_mean = float(np.mean(x))

    def subgradient(a: float) -> float:
        k = int(np.argmin(y - a * x))
        return x_mean - float(x[k])

    a0 = float((y[-1] - y[0]) / (x[-1] - x[0])) if x[-1] != x[0] else 1.0
    span = abs(a0) + 1.0
    lo, hi = a0 - span, a0 + span
    for _ in range(200):  # expand the bracket until it contains the optimum
        if subgradient(lo) >= 0.0 and subgradient(hi) <= 0.0:
            break
        lo, hi = lo - span, hi + span
        span *= 2.0
    else:
        raise ClockFitError("could not bracket the clock scale")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if subgradient(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    # The optimum is a hull edge; refine the slope from its two vertices exactly.
    a_mid = 0.5 * (lo + hi)
    resid_lo = y - lo * x
    resid_hi = y - hi * x
    k_right = int(np.argmin(resid_hi))  # active point for slopes just above optimum: x >= mean
    k_left = int(np.argmin(resid_lo))  # active point for slopes just below: x <= mean
    if x[k_right] != x[k_left]:
        a = float((y[k_right] - y[k_left]) / (x[k_right] - x[k_left]))
        if not (lo - 1e-12 * abs(lo) <= a <= hi + 1e-12 * abs(hi)):
            a = a_mid
    else:
        a = a_mid
    b = float(np.min(y - a * x))
    # t = r0 + b + a (h - h0)
    return a, h0, r0 + round(b)


def fit_piecewise_envelope(
    h: Int64[np.ndarray, " N"], r: Int64[np.ndarray, " N"], knots_hw: Int64[np.ndarray, " K"]
) -> Int64[np.ndarray, " K"]:
    """Continuous piecewise-linear lower envelope (eq:clock-lp with one line per window).

    Solves max sum_k f(h_k) s.t. f(h_k) <= r_k, f linear between ``knots_hw``,
    as a sparse LP with HiGHS.

    Args:
        h: hardware stamps (ns), shape (N,), within [knots_hw[0], knots_hw[-1]].
        r: receive times (ns), shape (N,).
        knots_hw: increasing knot times (ns), shape (K,), K >= 2.

    Returns:
        Host times at the knots (ns), shape (K,).
    """
    a, h_ref, t_ref = fit_affine_envelope(h, r)
    # Work in milliseconds relative to the affine fit, so the LP is well scaled.
    base_r = t_ref + np.rint(a * (h - h_ref).astype(np.float64)).astype(np.int64)
    y = (r - base_r).astype(np.float64) * 1e-6
    k = knots_hw.shape[0]
    seg = np.clip(np.searchsorted(knots_hw, h, side="right") - 1, 0, k - 2)
    w = (h - knots_hw[seg]).astype(np.float64) / (knots_hw[seg + 1] - knots_hw[seg]).astype(
        np.float64
    )
    n = int(h.shape[0])
    rows = np.concatenate([np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)])
    cols = np.concatenate([seg, seg + 1])
    vals = np.concatenate([1.0 - w, w])
    a_ub = _libs.sparse().csr_matrix((vals, (rows, cols)), shape=(n, k))
    c = -np.bincount(cols, weights=vals, minlength=k)  # maximise sum_k f(h_k)
    res = _libs.optimize().linprog(c, A_ub=a_ub, b_ub=y, bounds=[(None, None)] * k, method="highs")
    if not bool(res.success):
        raise ClockFitError(f"piecewise clock LP failed: {res.message!s}")
    f_ms = np.asarray(res.x, dtype=np.float64)
    base_knots = t_ref + np.rint(a * (knots_hw - h_ref).astype(np.float64)).astype(np.int64)
    return base_knots + np.rint(f_ms * 1e6).astype(np.int64)


def affine_piece(h: Int64[np.ndarray, " N"], r: Int64[np.ndarray, " N"]) -> ClockPiece:
    """Fit one affine piece and express it as a two-knot :class:`ClockPiece`."""
    a, h_ref, t_ref = fit_affine_envelope(h, r)
    knots_hw = np.array([int(h.min()), int(h.max())], dtype=np.int64)
    knots_host = t_ref + np.rint(a * (knots_hw - h_ref).astype(np.float64)).astype(np.int64)
    return ClockPiece(int(r[0]), int(r[-1]), knots_hw, knots_host)


def envelope_stats(
    r: Int64[np.ndarray, " N"],
    mapped: Int64[np.ndarray, " N"],
    probe_ns: int,
) -> EnvelopeStats:
    """Residual (transport delay) statistics and the envelope-drift probe.

    The drift probe is the largest, over windows of ``probe_ns`` receive time, of
    the smallest residual in the window. An affine envelope that fits touches
    (residual ~0) in every busy window; a drifting scale lifts some windows.
    A trailing window covering less than half of ``probe_ns`` is left out of the
    probe (unless it is the only one): a few late final messages alone in it would
    otherwise read as drift. An empty stream (every message dropped as fitting
    no clock piece) gives count 0 and NaN statistics.
    """
    if r.shape[0] == 0:
        nan = float("nan")
        return EnvelopeStats(0, nan, nan, nan, nan, nan)
    resid = (r - mapped).astype(np.float64) * 1e-9
    r0 = int(r.min())
    bins = (r - r0) // probe_ns
    last = int(bins.max())
    probe = np.ones(r.shape[0], dtype=bool)
    if last > 0 and int(r.max()) - (r0 + last * probe_ns) < probe_ns // 2:
        probe = bins < last
    order = np.argsort(bins[probe], kind="stable")
    b_sorted = bins[probe][order]
    starts = np.flatnonzero(np.r_[True, b_sorted[1:] != b_sorted[:-1]])
    mins = np.minimum.reduceat(resid[probe][order], starts)
    return EnvelopeStats(
        count=int(resid.shape[0]),
        median_s=float(np.median(resid)),
        p95_s=float(np.quantile(resid, 0.95)),
        max_s=float(resid.max()),
        min_s=float(resid.min()),
        drift_s=float(mins.max()),
    )


def fit_clock_map(
    h: Int64[np.ndarray, " N"],
    r: Int64[np.ndarray, " N"],
    *,
    reset_jump_ns: int,
    reorder_max_ns: int,
    window_ns: int,
    probe_ns: int,
    drift_max_s: float,
    min_delay_ns: int,
    max_delay_ns: int,
    agree_ns: int,
    span_margin_ns: int,
    min_piece_hw_ns: int,
    line_tol_ns: int,
) -> tuple[ClockMap, list[EnvelopeStats], list[bool]]:
    """Fit the session clock map from one message stream (sec:hw-clock).

    Pieces are split at clock resets. Each piece is affine unless its envelope
    drift probe exceeds ``drift_max_s``, in which case it is refitted
    piecewise-linear over ``window_ns`` windows joined continuously.

    Runs between stamp jumps are first joined into clock epochs
    (``group_epochs``), so that good data separated by glitches stays one
    epoch; then only a persistent epoch becomes a piece (``is_persistent``).
    Shorter or inconsistent epochs are stamp glitches: their messages are left
    out of the fit and ``ClockMap.assign`` reports them as fitting no piece.

    Args:
        h: hardware stamps (ns) in message order, shape (N,).
        r: receive times (ns), shape (N,).
        min_delay_ns, max_delay_ns: plausible transport delays for assigning
            messages to pieces (``ClockMap``).
        agree_ns: plausible pieces mapping a message within this of each other
            are one epoch (``ClockMap``).
        span_margin_ns: widening of each piece's hardware span for assignment.
        min_piece_hw_ns, line_tol_ns: persistence test of a new piece.

    Returns:
        The map, per-piece residual statistics, and per-piece "refitted piecewise" flags.
    """
    pieces: list[ClockPiece] = []
    stats: list[EnvelopeStats] = []
    piecewise: list[bool] = []
    for idx in group_epochs(h, r, reset_jump_ns, reorder_max_ns, max_delay_ns):
        if not is_persistent(h[idx], r[idx], min_piece_hw_ns, line_tol_ns):
            continue  # a stamp glitch: its messages fit no piece and are counted
        hs, rs = h[idx], r[idx]
        if hs.shape[0] < 2:
            continue
        piece = affine_piece(hs, rs)
        st = envelope_stats(rs, piece.apply(hs), probe_ns)
        refit = False
        if st.drift_s > drift_max_s:
            scale = float(piece.slopes(hs[:1])[0])
            step_hw = max(1, round(window_ns / scale))
            lo, hi = int(hs.min()), int(hs.max())
            n_win = max(1, int(np.ceil((hi - lo) / step_hw)))
            knots_hw = np.rint(np.linspace(lo, hi, n_win + 1)).astype(np.int64)
            knots_host = fit_piecewise_envelope(hs, rs, knots_hw)
            piece = ClockPiece(int(rs[0]), int(rs[-1]), knots_hw, knots_host)
            st = envelope_stats(rs, piece.apply(hs), probe_ns)
            refit = True
        pieces.append(piece)
        stats.append(st)
        piecewise.append(refit)
    if not pieces:
        raise ClockFitError("no clock piece has two or more messages")
    cmap = ClockMap(tuple(pieces), min_delay_ns, max_delay_ns, agree_ns, span_margin_ns)
    return cmap, stats, piecewise
