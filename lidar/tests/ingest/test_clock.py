"""Clock-map tests, spec sec:hw-clock and the ingest implementation box."""

from __future__ import annotations

import numpy as np
import pytest

from twinlidar import _libs
from twinlidar.ingest.clock import (
    ClockFitError,
    affine_piece,
    fit_affine_envelope,
    fit_clock_map,
)

from .synth import H0_NS, T0_NS, delays

# Plausible transport delays for assigning messages to clock pieces.
DELAYS = {
    "min_delay_ns": -10_000_000,
    "max_delay_ns": 10**9,
    "agree_ns": 1_000_000,
    "span_margin_ns": 100_000_000,
    "min_piece_hw_ns": 200_000_000,
    "line_tol_ns": 1_000_000,
}


def _stream(
    seed: int, a_true: float, duration_s: float, rate_hz: float, latency_s: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(duration_s * rate_hz)
    true = T0_NS + np.rint(np.arange(n) / rate_hz * 1e9).astype(np.int64)
    true += rng.integers(-20_000, 20_000, n)  # sampling jitter
    true.sort()
    h = H0_NS + np.rint((true - T0_NS) / a_true).astype(np.int64)
    r = true + round(latency_s * 1e9) + delays(rng, n)
    return h, r, true


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recovers_half_rate_clock(seed: int) -> None:
    """Scale 0.5 (map a = 2) and offset recovered to 1e-6 relative under one-sided delays."""
    duration = 60.0
    h, r, true = _stream(seed, 2.0, duration, 250.0)
    a, h_ref, t_ref = fit_affine_envelope(h, r)
    assert abs(a - 2.0) / 2.0 < 1e-6
    mapped = t_ref + np.rint(a * (h - h_ref)).astype(np.int64)
    # Offset: mapped time error relative to the session length.
    assert np.max(np.abs(mapped - true)) * 1e-9 / duration < 1e-6


def test_matches_linear_programme() -> None:
    """The exact hull solution equals eq:clock-lp solved by HiGHS."""
    h, r, _ = _stream(3, 1.995, 5.0, 250.0)
    a, h_ref, t_ref = fit_affine_envelope(h, r)
    x = (h - h[0]).astype(np.float64) * 1e-9
    y = (r - r[0]).astype(np.float64) * 1e-9
    n = x.shape[0]
    # min sum(y - a x - b)  <=>  max a sum(x) + n b,  s.t. a x + b <= y
    res = _libs.optimize().linprog(
        [-x.sum(), -n],
        A_ub=np.c_[x, np.ones(n)],
        b_ub=y,
        bounds=[(None, None), (None, None)],
        method="highs",
    )
    assert bool(res.success)
    a_lp, b_lp = float(res.x[0]), float(res.x[1])
    assert abs(a - a_lp) < 1e-7
    b_ours = (t_ref + a * (h[0] - h_ref) - r[0]) * 1e-9
    assert abs(b_ours - b_lp) < 1e-7


def test_imu_and_cloud_fits_agree() -> None:
    """Cloud messages (12 Hz, 80 ms publication latency) give the IMU's scale to 1e-4."""
    hi, ri, _ = _stream(4, 1.983, 30.0, 250.0)
    hc, rc, _ = _stream(5, 1.983, 30.0, 12.0, latency_s=0.080)
    a_i = float(affine_piece(hi, ri).slopes(hi[:1])[0])
    a_c = float(affine_piece(hc, rc).slopes(hc[:1])[0])
    assert abs(a_c - a_i) / a_i < 1e-4


def test_drifting_scale_is_refitted_piecewise() -> None:
    """A scale drifting by 0.02% over 300 s trips the drift probe and is fitted piecewise."""
    rng = np.random.default_rng(6)
    n = 300 * 250
    true = T0_NS + np.rint(np.arange(n) / 250.0 * 1e9).astype(np.int64)
    tau = (true - T0_NS) * 1e-9
    # h(t) with a slowly changing rate: dh/dt = 0.5 (1 + 2e-4 t / 300).
    h_s = 0.5 * (tau + 1e-4 * tau**2 / 300.0)
    h = H0_NS + np.rint(h_s * 1e9).astype(np.int64)
    r = true + delays(rng, n)
    cmap, stats, piecewise = fit_clock_map(
        h,
        r,
        reset_jump_ns=5 * 10**9,
        reorder_max_ns=10**9,
        window_ns=60 * 10**9,
        probe_ns=10 * 10**9,
        drift_max_s=1e-3,
        **DELAYS,
    )
    assert piecewise == [True]
    err = np.abs(cmap.apply(h, r) - true) * 1e-9
    assert err.max() < 1e-3  # chord error of 60 s windows ~0.3 ms, plus delays
    assert stats[0].drift_s < 1e-3


def test_clock_reset_starts_new_piece() -> None:
    h1, r1, t1 = _stream(7, 2.0, 10.0, 250.0)
    h2, r2, t2 = _stream(8, 2.0, 10.0, 250.0)
    shift = 12 * 10**9  # second part recorded 12 s later, hardware clock reset to H0
    h = np.r_[h1, h2]
    r = np.r_[r1, r2 + shift]
    true = np.r_[t1, t2 + shift]
    cmap, _, _ = fit_clock_map(
        h,
        r,
        reset_jump_ns=5 * 10**9,
        reorder_max_ns=10**9,
        window_ns=60 * 10**9,
        probe_ns=10 * 10**9,
        drift_max_s=1e-3,
        **DELAYS,
    )
    assert len(cmap.pieces) == 2
    assert np.max(np.abs(cmap.apply(h, r) - true)) < 100_000  # 0.1 ms


def test_late_final_message_is_not_drift() -> None:
    """A 50 ms-late final message alone in a short trailing probe bin is not drift."""
    h, r, _ = _stream(9, 2.0, 20.0, 250.0)
    r = r.copy()
    r[-1] = r[-2] + 50_000_000
    _, stats, piecewise = fit_clock_map(
        h,
        r,
        reset_jump_ns=5 * 10**9,
        reorder_max_ns=10**9,
        window_ns=60 * 10**9,
        probe_ns=10 * 10**9,
        drift_max_s=1e-3,
        **DELAYS,
    )
    assert stats[0].drift_s < 1e-3
    assert not piecewise[0]


def _reset_streams() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Two 10 s IMU epochs; the hardware clock restarts at H0 when the second begins."""
    h1, r1, t1 = _stream(10, 2.0, 10.0, 250.0)
    h2, r2, t2 = _stream(11, 2.0, 10.0, 250.0)
    shift = 10 * 10**9 + 4_000_000
    return h1, r1, t1, h2, r2 + shift, t2 + shift


def _fit(h: np.ndarray, r: np.ndarray):
    return fit_clock_map(
        h,
        r,
        reset_jump_ns=5 * 10**9,
        reorder_max_ns=10**9,
        window_ns=60 * 10**9,
        probe_ns=10 * 10**9,
        drift_max_s=1e-3,
        **DELAYS,
    )


def test_late_pre_reset_message_keeps_its_epoch() -> None:
    """A message stamped before a reset but received after it maps with its own epoch."""
    h1, r1, t1, h2, r2, _ = _reset_streams()
    cmap, _, _ = _fit(np.r_[h1, h2], np.r_[r1, r2])
    assert len(cmap.pieces) == 2
    # The last pre-reset message, received 30 ms after the first post-reset one.
    h_late = h1[-1:]
    r_late = r2[:1] + 30_000_000
    assert cmap.assign(h_late, r_late).tolist() == [0]
    assert abs(int(cmap.apply(h_late, r_late)[0]) - int(t1[-1])) < 100_000  # 0.1 ms


def test_single_message_piece_is_not_extrapolated() -> None:
    """One corrupt hardware stamp fits no piece: it is reported, not mapped by a neighbour."""
    h, r, _ = _stream(12, 2.0, 8.0, 250.0)
    h = h.copy()
    h[1000] += 3_000 * 10**9  # a 3000 s glitch forms a one-message piece
    cmap, _, _ = _fit(h, r)
    idx = cmap.assign(h, r)
    assert idx[1000] == -1
    assert np.all(np.delete(idx, 1000) >= 0)
    with pytest.raises(ClockFitError):
        cmap.apply(h, r)


def test_scattered_glitches_do_not_cut_the_piece() -> None:
    """Five glitches 37 messages apart: one piece, exactly the five glitches unassigned.

    Before the persistence rule they cut the data into 0.07 s pieces whose
    extrapolated maps disagreed by up to 6 ms, and 827 of 1000 messages were dropped.
    """
    h, r, true = _stream(13, 2.0, 4.0, 250.0)
    h = h.copy()
    bad = np.arange(500, 500 + 37 * 5, 37)
    h[bad] += 3_000 * 10**9 * np.arange(1, 6)
    cmap, _, _ = _fit(h, r)
    assert len(cmap.pieces) == 1
    idx = cmap.assign(h, r)
    assert np.flatnonzero(idx < 0).tolist() == bad.tolist()
    keep = np.ones(int(h.shape[0]), dtype=bool)
    keep[bad] = False
    good = np.flatnonzero(keep)
    assert np.max(np.abs(cmap.apply(h[good], r[good]) - true[good])) < 100_000  # 0.1 ms


def test_consistent_short_excursion_is_a_glitch() -> None:
    """Five stamps shifted alike (16 ms of hardware time) are a glitch, not a piece."""
    h, r, _ = _stream(14, 2.0, 4.0, 250.0)
    h = h.copy()
    h[500:505] += 3_000 * 10**9
    cmap, _, _ = _fit(h, r)
    assert len(cmap.pieces) == 1
    assert np.flatnonzero(cmap.assign(h, r) < 0).tolist() == [500, 501, 502, 503, 504]


@pytest.mark.parametrize(("tail_s", "n_pieces"), [(0.3, 1), (0.6, 2)])
def test_reset_must_persist_0p2_s_hardware(tail_s: float, n_pieces: int) -> None:
    """A reset whose new stamps last 0.15 s of hardware time is a glitch; 0.3 s is a piece."""
    h1, r1, _ = _stream(15, 2.0, 4.0, 250.0)
    h2, r2, _ = _stream(16, 2.0, tail_s, 250.0)  # tail_s host = tail_s / 2 hardware
    shift = 4 * 10**9 + 4_000_000
    cmap, _, _ = _fit(np.r_[h1, h2], np.r_[r1, r2 + shift])
    assert len(cmap.pieces) == n_pieces
    unassigned = int(np.count_nonzero(cmap.assign(np.r_[h1, h2], np.r_[r1, r2 + shift]) < 0))
    assert unassigned == (h2.shape[0] if n_pieces == 1 else 0)


def test_piece_not_applied_beyond_its_span() -> None:
    """A message 0.5 s of hardware time past the piece's data fits no piece; 0.05 s does."""
    h, r, _ = _stream(17, 2.0, 4.0, 250.0)
    cmap, _, _ = _fit(h, r)
    (piece,) = cmap.pieces
    for past_s, expected in ((0.05, 0), (0.5, -1)):
        h_new = np.array([int(h.max()) + round(past_s * 1e9)], dtype=np.int64)
        r_new = piece.apply(h_new) + 500_000  # a plausible 0.5 ms delay
        assert cmap.assign(h_new, r_new).tolist() == [expected]


def test_frequent_glitches_keep_the_epoch() -> None:
    """A glitch every 75 samples: every good run is under 0.2 s, but together they are one piece.

    Persistence tested run by run discarded all good data and the fit failed.
    """
    h, r, true = _stream(20, 2.0, 4.0, 250.0)
    h = h.copy()
    bad = np.arange(37, int(h.shape[0]), 75)
    h[bad] += 3_000 * 10**9 * np.arange(1, bad.shape[0] + 1)
    cmap, _, _ = _fit(h, r)
    assert len(cmap.pieces) == 1
    assert np.flatnonzero(cmap.assign(h, r) < 0).tolist() == bad.tolist()
    keep = np.ones(int(h.shape[0]), dtype=bool)
    keep[bad] = False
    assert np.max(np.abs(cmap.apply(h[keep], r[keep]) - true[keep])) < 100_000  # 0.1 ms


def test_glitches_never_join_a_real_reset() -> None:
    """Glitches on both sides of a real reset: two pieces, each epoch's data joined."""
    h1, r1, t1 = _stream(21, 2.0, 4.0, 250.0)
    h2, r2, t2 = _stream(22, 2.0, 4.0, 250.0)
    shift = 4 * 10**9 + 4_000_000  # the clock restarts at H0
    h = np.r_[h1, h2]
    r = np.r_[r1, r2 + shift]
    true = np.r_[t1, t2 + shift]
    bad = np.concatenate([np.arange(37, 1000, 75), np.arange(1037, 2000, 75)])
    h[bad] += 3_000 * 10**9 * np.arange(1, bad.shape[0] + 1)
    cmap, _, _ = _fit(h, r)
    assert len(cmap.pieces) == 2
    assert np.flatnonzero(cmap.assign(h, r) < 0).tolist() == bad.tolist()
    keep = np.ones(int(h.shape[0]), dtype=bool)
    keep[bad] = False
    assert np.max(np.abs(cmap.apply(h[keep], r[keep]) - true[keep])) < 100_000  # 0.1 ms
