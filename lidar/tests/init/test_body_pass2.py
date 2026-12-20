"""Chunk-mask helpers of the second pass (sec:body-pass2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from twinlidar.ingest.body_mask import VoxelGrid
from twinlidar.init.body_pass2 import ChunkMask, empty_chunk_mask, load_chunk_mask, second_pass
from twinlidar.init.config import load_init_config
from twinlidar.init.odometry import SessionData
from twinlidar.trajectory import Spline


def _mask() -> ChunkMask:
    grid = VoxelGrid.make(0.05, 0.6)
    a = grid.index(np.array([[0.1, 0.0, 0.0]]))
    b = grid.index(np.array([[0.0, 0.2, 0.0]]))
    return ChunkMask(
        np.array([0, 10, 20], dtype=np.int64),
        np.array([20, 30, 40], dtype=np.int64),
        np.array([False, True, False]),
        np.array([0, 1, 1, 3], dtype=np.int64),
        np.r_[a, a, b].astype(np.int32),
        grid,
    )


def test_point_flags_use_the_chunk_nearest_in_time() -> None:
    m = _mask()
    # Centres 10, 20, 30: boundaries at 15 and 25 (ingest labelling rule).
    t = np.array([0, 14, 15, 24, 25, 39], dtype=np.int64)
    np.testing.assert_array_equal(m.chunk_of(t), [0, 0, 1, 1, 2, 2])
    xa = np.tile([0.1, 0.0, 0.0], (6, 1))
    xb = np.tile([0.0, 0.2, 0.0], (6, 1))
    np.testing.assert_array_equal(m.point_flags(t, xa), [True, True, False, False, True, True])
    np.testing.assert_array_equal(m.point_flags(t, xb), [False] * 4 + [True, True])
    far = np.tile([5.0, 0.0, 0.0], (6, 1))
    assert not m.point_flags(t, far).any()


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    m = _mask()
    m.save(tmp_path / "m.npz", {"extra": np.arange(3)})
    r = load_chunk_mask(tmp_path / "m.npz")
    for name in ("chunk_t0_ns", "chunk_t1_ns", "chunk_inherited", "chunk_offsets", "voxels"):
        np.testing.assert_array_equal(getattr(r, name), getattr(m, name))
    assert r.grid == m.grid


def test_empty_chunk_mask_overlaps_by_half_and_covers_the_span() -> None:
    grid = VoxelGrid.make(0.05, 0.6)
    m = empty_chunk_mask(0, 100_000_000_000, 30.0, grid)
    np.testing.assert_array_equal(np.diff(m.chunk_t0_ns), 15_000_000_000)
    assert m.chunk_t0_ns[0] == 0
    assert m.chunk_t1_ns[-1] >= 100_000_000_000
    assert m.voxels.shape == (0,)
    assert not m.point_flags(np.array([5], dtype=np.int64), np.zeros((1, 3))).any()


def test_second_pass_without_candidates_keeps_the_mask() -> None:
    """No usable return inside the ball (e.g. no operator, open space): nothing to test."""
    m = _mask()
    n = 50
    t = np.arange(n, dtype=np.int64) * 1_000_000
    x = np.tile(np.array([3.0, 0.0, 0.0], dtype=np.float32), (n, 1))  # outside r_b
    data = SessionData(
        t,
        x,
        np.ones(n, dtype=bool),
        t,
        np.zeros((n, 3)),
        np.zeros((n, 3)),
        np.eye(4),
        0,
        0,
        False,
    )
    sp = Spline(-50_000_000, 50_000_000, np.tile(np.eye(3), (6, 1, 1)), np.zeros((6, 3)))
    r = second_pass(data, sp, m, load_init_config().body_pass2, 100_000_000)
    assert r.mask is m
    assert r.n_tested == 0
    assert r.added.shape == (0,)
