"""Point-time ordering tests, spec sec:point-time (paragraph Ordering)."""

from __future__ import annotations

import numpy as np
import pytest

from twinlidar.ingest.ordering import CloudOrdering, check_cloud_ordering

from .synth import packet_times


def _check(t: np.ndarray) -> CloudOrdering:
    return check_cloud_ordering(
        t, max_backward_s=5e-4, packet_size=300, boundary_slot_tolerance=40, step_tolerance=0.05
    )


INC = 7.7337e-6


def test_boundary_overlaps_are_tolerated() -> None:
    for seed in range(20):
        t = packet_times(np.random.default_rng(seed), 18, INC).astype(np.float32)
        res = _check(t)
        assert res.errors == ()
        assert abs(res.increment_s - INC) < 1e-8
        d = np.diff(t.astype(np.float64))
        assert res.n_backward == int(np.count_nonzero(d < 0))
        np.testing.assert_allclose(sorted(res.backward_sizes_s), sorted(-d[d < 0]))


def test_large_boundary_step_is_an_error() -> None:
    rng = np.random.default_rng(1)
    t = packet_times(rng, 18, INC, max_drop=0, max_overlap_s=0.0)
    # Make packet 5 start 0.6 ms before packet 4 ends.
    t[1500:] -= (t[1500] - t[1499]) + 6e-4
    res = _check(t.astype(np.float32))
    assert any("exceeds" in e for e in res.errors)


def test_backward_step_inside_packet_is_an_error() -> None:
    rng = np.random.default_rng(2)
    t = packet_times(rng, 18, INC, max_drop=0, max_overlap_s=0.0)
    t[150 + 900 :] -= 5e-5  # 50 us backward step in the middle of packet 3
    res = _check(t.astype(np.float32))
    assert any("inside a packet" in e for e in res.errors)


def test_reference_bag_rule_on_dropped_returns() -> None:
    """Packets with up to 35 dropped returns (as on the reference bag) are not flagged."""
    rng = np.random.default_rng(3)
    t = packet_times(rng, 18, INC, max_drop=35)
    assert _check(t.astype(np.float32)).errors == ()


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("where", [0, 299, 599])
def test_non_finite_time_rejected(value: float, where: int) -> None:
    """A NaN or infinite point time is an ordering error, wherever it is."""
    t = np.arange(600) * 1.5625e-5
    t[where] = value
    res = check_cloud_ordering(
        t, max_backward_s=5e-4, packet_size=300, boundary_slot_tolerance=40, step_tolerance=0.05
    )
    assert res.errors
    assert "non-finite" in res.errors[0]


def test_repeated_time_inside_packet_is_an_error() -> None:
    """sec:point-time: within a packet times strictly increase; an equal step is an error."""
    rng = np.random.default_rng(4)
    t = packet_times(rng, 18, INC, max_drop=0, max_overlap_s=0.0)
    t[150] = t[149]  # mid-packet repeat
    res = _check(t.astype(np.float64))
    assert any("repeated time inside a packet" in e for e in res.errors)


def test_hidden_boundary_does_not_widen_tolerance() -> None:
    """A backward step 70 returns before a packet ends is inside the packet.

    The previous packet's boundary step looks regular, so the run spans two
    packets (530 slots); a tolerance growing with the packets (2 x 40) accepted it.
    """
    t = np.arange(18 * 300, dtype=np.float64) * INC  # boundaries all look regular
    t[900:] += 0.5 * INC  # one visible (irregular) boundary, after return 899
    t[1430:] -= 2e-5  # backward step after return 1429: 530 returns into the run
    res = _check(t.astype(np.float64))
    assert any("inside a packet" in e for e in res.errors)


def test_boundary_hidden_run_with_missing_returns_passes() -> None:
    """Two packets in one run, 35 returns missing in total: the closing step is a boundary."""
    t = np.arange(18 * 300, dtype=np.float64) * INC
    t[900:] += 0.5 * INC  # visible boundary after return 899
    keep = np.ones(t.shape[0], dtype=bool)
    keep[1465:1500] = False  # 35 returns missing at the end of the second packet
    t[1500:] -= 4e-4  # 400 us overlap: backward step at the next boundary
    res = _check(t[keep])
    assert res.errors == ()
    assert res.n_backward == 1


def test_irregular_step_inside_packet_drops_that_packet_only() -> None:
    """sec:point-time: an in-packet step that is not a whole multiple drops its packet."""
    t = np.arange(6 * 300, dtype=np.float64) * INC
    for b in range(1, 6):
        t[300 * b :] += 0.5 * INC  # visible (irregular) boundaries after 299, 599, ...
    t[750:] += 0.5 * INC  # 1.5 increments after return 749: inside packet 2
    res = _check(t)
    assert any("irregular step" in e for e in res.errors)
    expected = np.ones(t.shape[0], dtype=bool)
    expected[600:900] = False
    np.testing.assert_array_equal(res.keep, expected)


def test_large_boundary_step_drops_both_packets() -> None:
    """A backward step over 0.5 ms at a boundary drops the packets on both sides."""
    t = np.arange(6 * 300, dtype=np.float64) * INC
    for b in range(1, 6):
        t[300 * b :] += 0.5 * INC
    t[900:] -= 6e-4  # boundary after return 899 steps back 0.6 ms
    res = _check(t)
    assert any("exceeds" in e for e in res.errors)
    expected = np.ones(t.shape[0], dtype=bool)
    expected[600:1200] = False
    np.testing.assert_array_equal(res.keep, expected)


def test_clean_cloud_keeps_every_return() -> None:
    t = packet_times(np.random.default_rng(5), 18, INC)
    res = _check(t.astype(np.float32))
    assert res.errors == ()
    assert res.keep.all()
