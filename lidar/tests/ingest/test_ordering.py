"""Point-time ordering tests, spec sec:point-time (paragraph Ordering)."""

from __future__ import annotations

import numpy as np
import pytest

from twinlidar.ingest.ordering import CloudOrdering, check_cloud_ordering

from .synth import packet_times


def _check(t: np.ndarray) -> CloudOrdering:
    return check_cloud_ordering(
        t, max_backward_s=5e-4, packet_size=300, max_dropped_per_packet=40, step_tolerance=0.05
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
        t, max_backward_s=5e-4, packet_size=300, max_dropped_per_packet=40, step_tolerance=0.05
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
