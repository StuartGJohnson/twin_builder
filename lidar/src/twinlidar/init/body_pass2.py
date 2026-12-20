"""Second pass for sensor-fixed returns (sec:body-pass2).

With the initial trajectory, a body carried behind the sensor occupies world space
that the sensor saw empty shortly before. Returns in L-voxels of the ingest grid
(sec:body-mask) are tested against a world free-space record built from the
subsampled rays, and L-voxels whose testable returns are mostly contradicted join
the chunk mask (eq:body-pass2).

The free-space record is kept only for the world voxels that the tested returns fall
in, and each ray is traversed only as far as such a voxel can lie: the sensor's
largest displacement over the following [Delta_min, Delta_max], plus r_b and a voxel
diagonal. Both restrictions leave the result unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Bool, Float64, Int32, Int64

from twinlidar.ingest.body_mask import VoxelGrid
from twinlidar.init.config import BodyPass2Config
from twinlidar.init.odometry import SessionData
from twinlidar.init.voxel_map import voxel_keys
from twinlidar.init.window import subsample
from twinlidar.trajectory.spline import Spline, evaluate

_RAY_BATCH: int = 20_000  # rays per traversal batch (memory bound)


@dataclass(frozen=True)
class ChunkMask:
    """Per-chunk sensor-fixed L-voxel sets (artefact ``body_mask.npz``, sec:body-mask).

    Attributes:
        chunk_t0_ns, chunk_t1_ns: chunk spans (ns), shape (C,).
        chunk_inherited: the ingest chunk inherited its mask, shape (C,).
        chunk_offsets: start of each chunk's voxels in ``voxels``, shape (C + 1,).
        voxels: flat voxel indices of every chunk mask, concatenated.
        grid: the L voxel grid.
    """

    chunk_t0_ns: Int64[np.ndarray, " C"]
    chunk_t1_ns: Int64[np.ndarray, " C"]
    chunk_inherited: Bool[np.ndarray, " C"]
    chunk_offsets: Int64[np.ndarray, " C1"]
    voxels: Int32[np.ndarray, " V"]
    grid: VoxelGrid

    @property
    def n_chunks(self) -> int:
        return int(self.chunk_t0_ns.shape[0])

    def chunk_voxels(self, c: int) -> Int64[np.ndarray, " M"]:
        return self.voxels[self.chunk_offsets[c] : self.chunk_offsets[c + 1]].astype(np.int64)

    def chunk_of(self, t_ns: Int64[np.ndarray, " N"]) -> Int64[np.ndarray, " N"]:
        """Chunk whose centre is nearest in time (the ingest labelling rule)."""
        centres = (self.chunk_t0_ns + self.chunk_t1_ns) // 2
        mids = (centres[:-1] + centres[1:]) // 2
        return np.searchsorted(mids, np.asarray(t_ns, dtype=np.int64), side="right").astype(
            np.int64
        )

    def point_flags(self, t_ns: Int64[np.ndarray, " N"], x_l: np.ndarray) -> Bool[np.ndarray, " N"]:
        """Per-return sensor-fixed flag: its L-voxel is in its chunk's mask."""
        flat = self.grid.index(x_l)
        chunk = self.chunk_of(t_ns)
        flag = np.zeros(flat.shape[0], dtype=bool)
        for c in range(self.n_chunks):
            sel = np.flatnonzero(chunk == c)
            vox = self.chunk_voxels(c)
            if sel.shape[0] and vox.shape[0]:
                v = flat[sel]
                flag[sel] = (v >= 0) & np.isin(v, vox)
        return flag

    def save(self, path: Path, extra: dict[str, np.ndarray] | None = None) -> None:
        """Write in the ingest ``body_mask.npz`` layout (plus optional extra arrays)."""
        arrays: dict[str, Any] = {  # Any: npz members of several dtypes
            "chunk_t0_ns": self.chunk_t0_ns,
            "chunk_t1_ns": self.chunk_t1_ns,
            "chunk_inherited": self.chunk_inherited,
            "chunk_offsets": self.chunk_offsets,
            "voxels": self.voxels,
            "voxel_m": np.float64(self.grid.voxel_m),
            "radius_m": np.float64(self.grid.radius_m),
            "grid_half": np.int64(self.grid.half),
            **(extra or {}),
        }
        np.savez_compressed(path, **arrays)


def load_chunk_mask(path: Path) -> ChunkMask:
    """Read an ingest (or init) ``body_mask.npz``."""
    with np.load(path) as z:
        grid = VoxelGrid(float(z["voxel_m"]), float(z["radius_m"]), int(z["grid_half"]))
        return ChunkMask(
            np.asarray(z["chunk_t0_ns"], dtype=np.int64),
            np.asarray(z["chunk_t1_ns"], dtype=np.int64),
            np.asarray(z["chunk_inherited"], dtype=bool),
            np.asarray(z["chunk_offsets"], dtype=np.int64),
            np.asarray(z["voxels"], dtype=np.int32),
            grid,
        )


def empty_chunk_mask(t0_ns: int, t1_ns: int, chunk_s: float, grid: VoxelGrid) -> ChunkMask:
    """Chunks of ``chunk_s`` overlapping by half (as ingest makes them), all empty."""
    chunk_ns = round(chunk_s * 1e9)
    hop = max(chunk_ns // 2, 1)
    starts = np.arange(t0_ns, max(t0_ns + 1, t1_ns - chunk_ns + hop), hop, dtype=np.int64)
    ends = np.minimum(starts + chunk_ns, t1_ns + 1)
    c = starts.shape[0]
    return ChunkMask(
        starts,
        ends,
        np.zeros(c, dtype=bool),
        np.zeros(c + 1, dtype=np.int64),
        np.zeros(0, dtype=np.int32),
        grid,
    )


@dataclass(frozen=True)
class Pass2Result:
    """Outcome of the second pass.

    Attributes:
        mask: ingest mask plus the second-pass voxels, per chunk.
        added: per chunk, the voxels added by this pass (flat indices), concatenated.
        added_offsets: start of each chunk's added voxels, shape (C + 1,).
        n_tested: candidate returns (in the ball, not masked before).
        n_testable: returns with a_i = 1.
        n_contradicted: returns with e_i = 1.
    """

    mask: ChunkMask
    added: Int64[np.ndarray, " A"]
    added_offsets: Int64[np.ndarray, " C1"]
    n_tested: int
    n_testable: int
    n_contradicted: int


def _origins(spline: Spline, t_ns: Int64[np.ndarray, " N"], t_bl: np.ndarray) -> np.ndarray:
    """Lidar origin o_W (m) at each time: p + R p_BL."""
    st = evaluate(spline, t_ns)
    return st.p + np.einsum("nij,j->ni", st.r, t_bl[:3, 3])


def _reach(
    spline: Spline, t_bl: np.ndarray, delta_min_ns: int, delta_max_ns: int, pad_m: float
) -> tuple[Int64[np.ndarray, " K"], Float64[np.ndarray, " K"]]:
    """Per knot interval: how far a ray from that interval needs to be traversed (m).

    The largest distance from the lidar origin during the interval to its origin over
    the following [Delta_min, Delta_max], plus ``pad_m`` and the interval's own motion.
    """
    t = np.arange(spline.t_start_ns, spline.t_end_ns, spline.dt_ns, dtype=np.int64)
    o = _origins(spline, t, t_bl)
    step = np.linalg.norm(np.diff(o, axis=0), axis=1)
    lo = int(np.ceil(delta_min_ns / spline.dt_ns)) - 1
    hi = int(np.ceil(delta_max_ns / spline.dt_ns)) + 1
    reach = np.empty(t.shape[0])
    for i in range(t.shape[0]):
        a, b = min(i + max(lo, 0), t.shape[0] - 1), min(i + hi, t.shape[0] - 1)
        d = np.linalg.norm(o[a : b + 1] - o[i], axis=1)
        reach[i] = (float(d.max()) if d.shape[0] else 0.0) + float(
            step[i] if i < step.shape[0] else 0.0
        )
    return t, reach + pad_m


def _records(
    query: Int64[np.ndarray, " Q"],
    keys: Int64[np.ndarray, " R"],
    t_ns: Int64[np.ndarray, " R"],
) -> tuple[Int64[np.ndarray, " S"], Int64[np.ndarray, " S"]]:
    """(query index, time) of the records whose key is in ``query`` (sorted keys)."""
    if query.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    pos = np.searchsorted(query, keys)
    pos = np.minimum(pos, query.shape[0] - 1)
    ok = query[pos] == keys
    return pos[ok], t_ns[ok]


def _count_in(
    rec_q: Int64[np.ndarray, " S"],
    rec_t: Int64[np.ndarray, " S"],
    q: Int64[np.ndarray, " N"],
    t_lo: Int64[np.ndarray, " N"],
    t_hi: Int64[np.ndarray, " N"],
    t_ref: int,
    span: int,
) -> Int64[np.ndarray, " N"]:
    """Number of records of voxel q with time in [t_lo, t_hi], per query."""
    comp = np.sort(rec_q * span + (rec_t - t_ref))
    a = np.searchsorted(comp, q * span + (t_lo - t_ref), side="left")
    b = np.searchsorted(comp, q * span + (t_hi - t_ref), side="right")
    return (b - a).astype(np.int64)


def second_pass(
    data: SessionData,
    spline: Spline,
    mask: ChunkMask,
    cfg: BodyPass2Config,
    sweep_ns: int,
) -> Pass2Result:
    """sec:body-pass2 over the whole session.

    Args:
        data: the session; ``usable`` is the current (ingest) mask.
        spline: the initial trajectory T_WB.
        mask: the ingest chunk mask (its grid defines the L-voxels and s_b).
        cfg: second-pass parameters.
        sweep_ns: the "sweep" of the ray subsampling (ns).
    """
    grid = mask.grid
    s_b = grid.voxel_m
    inside = (data.t_ns >= spline.t_start_ns) & (data.t_ns < spline.t_end_ns)
    # Candidates: usable returns in an L-voxel of the ball.
    flat = grid.index(data.x_l)
    ball = grid.in_ball()
    cand = np.flatnonzero(inside & data.usable & (flat >= 0) & ball[np.maximum(flat, 0)])
    if cand.shape[0] == 0:  # nothing in the ball to test: the mask is unchanged
        c = mask.n_chunks
        return Pass2Result(
            mask, np.zeros(0, dtype=np.int64), np.zeros(c + 1, dtype=np.int64), 0, 0, 0
        )
    c_t = data.t_ns[cand]
    st = evaluate(spline, c_t)
    q_l = data.x_l[cand].astype(np.float64) @ data.t_bl[:3, :3].T + data.t_bl[:3, 3]
    c_w = np.einsum("nij,nj->ni", st.r, q_l) + st.p
    c_key = voxel_keys(c_w, s_b)
    query = np.unique(c_key)
    c_q = np.searchsorted(query, c_key)

    # Rays: usable returns, one per ray_cell_m L-cell per sweep.
    idx = np.flatnonzero(inside & data.usable)
    pick = idx[
        subsample(
            data.t_ns[idx],
            data.x_l[idx],
            int(data.t_ns[idx[0]]) if idx.shape[0] else 0,
            sweep_ns,
            cfg.ray_cell_m,
            np.random.default_rng(0),
        )
    ]
    r_t = data.t_ns[pick]
    o = _origins(spline, r_t, data.t_bl)
    st_r = evaluate(spline, r_t)
    q_r = data.x_l[pick].astype(np.float64) @ data.t_bl[:3, :3].T + data.t_bl[:3, 3]
    end = np.einsum("nij,nj->ni", st_r.r, q_r) + st_r.p
    ray = end - o
    rng = np.linalg.norm(ray, axis=1)
    u = ray / np.maximum(rng, 1e-9)[:, None]

    hit_q, hit_t = _records(query, voxel_keys(end, s_b), r_t)

    kt, reach = _reach(
        spline,
        data.t_bl,
        round(cfg.min_delay_s * 1e9),
        round(cfg.max_delay_s * 1e9),
        grid.radius_m + 2.0 * np.sqrt(3.0) * s_b,
    )
    ray_reach = reach[np.clip(np.searchsorted(kt, r_t, side="right") - 1, 0, kt.shape[0] - 1)]
    length = np.minimum(rng - cfg.margin_m, ray_reach)
    step = 0.5 * s_b
    pass_q: list[np.ndarray] = []
    pass_t: list[np.ndarray] = []
    for b0 in range(0, pick.shape[0], _RAY_BATCH):
        sl = slice(b0, b0 + _RAY_BATCH)
        n_s = np.maximum(np.floor(length[sl] / step).astype(np.int64), 0)
        if int(n_s.sum()) == 0:
            continue
        ray_id: Int64[np.ndarray, " S"] = np.repeat(np.arange(n_s.shape[0], dtype=np.int64), n_s)
        start: Int64[np.ndarray, " B"] = np.cumsum(n_s) - n_s
        j: Int64[np.ndarray, " S"] = np.arange(ray_id.shape[0], dtype=np.int64) - start[ray_id]
        s: Float64[np.ndarray, " S"] = (j + 0.5) * step
        pts: Float64[np.ndarray, "S 3"] = o[sl][ray_id] + u[sl][ray_id] * s[:, None]
        keys = voxel_keys(pts, s_b)
        pq, pt = _records(query, keys, r_t[sl][ray_id])
        if pq.shape[0]:  # one pass record per (ray, voxel); a ray's time is unique
            comb = np.unique(np.c_[pq, pt], axis=0)
            pass_q.append(comb[:, 0])
            pass_t.append(comb[:, 1])
    p_q = np.concatenate(pass_q) if pass_q else np.zeros(0, dtype=np.int64)
    p_t = np.concatenate(pass_t) if pass_t else np.zeros(0, dtype=np.int64)

    # Earlier-empty test (eq:body-pass2).
    t_ref = int(spline.t0_ns)
    span = int(spline.t_end_ns - spline.t0_ns) + 1
    lo = c_t - round(cfg.max_delay_s * 1e9)
    hi = c_t - round(cfg.min_delay_s * 1e9)
    n_pass = _count_in(p_q, p_t, c_q, lo, hi, t_ref, span)
    n_hit = _count_in(hit_q, hit_t, c_q, lo, hi, t_ref, span)
    a = (n_pass > 0) | (n_hit > 0)
    e = (n_pass > 0) & (n_hit == 0)

    # Score per L-voxel and chunk.
    chunk = mask.chunk_of(c_t)
    v = flat[cand]
    added: list[np.ndarray] = []
    vox_all: list[np.ndarray] = []
    for c in range(mask.n_chunks):
        sel = chunk == c
        old = mask.chunk_voxels(c)
        if np.any(sel):
            n_v = np.bincount(v[sel], weights=a[sel].astype(np.float64), minlength=grid.count)
            e_v = np.bincount(v[sel], weights=e[sel].astype(np.float64), minlength=grid.count)
            ok = (n_v >= cfg.min_testable) & (e_v >= cfg.min_contradicted * np.maximum(n_v, 1.0))
            new = np.setdiff1d(np.flatnonzero(ok), old)
        else:
            new = np.zeros(0, dtype=np.int64)
        added.append(new.astype(np.int64))
        vox_all.append(np.union1d(old, new).astype(np.int64))
    offsets = np.r_[0, np.cumsum([x.shape[0] for x in vox_all])].astype(np.int64)
    add_off = np.r_[0, np.cumsum([x.shape[0] for x in added])].astype(np.int64)
    out = ChunkMask(
        mask.chunk_t0_ns,
        mask.chunk_t1_ns,
        mask.chunk_inherited,
        offsets,
        (np.concatenate(vox_all) if vox_all else np.zeros(0)).astype(np.int32),
        grid,
    )
    return Pass2Result(
        mask=out,
        added=np.concatenate(added) if added else np.zeros(0, dtype=np.int64),
        added_offsets=add_off,
        n_tested=int(cand.shape[0]),
        n_testable=int(np.count_nonzero(a)),
        n_contradicted=int(np.count_nonzero(e)),
    )
