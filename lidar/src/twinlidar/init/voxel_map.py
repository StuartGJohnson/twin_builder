"""Hashed voxel map of the initialiser (sec:init-map).

Each voxel of edge s_v stores the sufficient statistics of its points in W: the count
n, the sum of x and the sum of outer products x x^T. Adding points is O(1) per point;
mean, covariance and the plane test of eq:init-planarity follow directly.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar.init.config import MapConfig

_OFFSET: int = 1 << 20  # voxel index offset, so packed keys are non-negative
_BITS: int = 21


def voxel_keys(x: Float64[np.ndarray, "N 3"], voxel_m: float) -> Int64[np.ndarray, " N"]:
    """Packed int64 key of the voxel of each point (m, W): 21 bits per axis."""
    ijk = np.floor(np.asarray(x, dtype=np.float64) / voxel_m).astype(np.int64) + _OFFSET
    if ijk.size and (int(ijk.min()) < 0 or int(ijk.max()) >= (1 << _BITS)):
        raise ValueError("point outside the voxel key range (more than 500 km at 0.5 m)")
    return (ijk[..., 0] << (2 * _BITS)) | (ijk[..., 1] << _BITS) | ijk[..., 2]


class VoxelMap:
    """Voxel sufficient statistics and their plane fits (sec:init-map).

    Attributes are grown in place as voxels are added; row r of every array belongs
    to the voxel whose key maps to r.
    """

    def __init__(self, cfg: MapConfig) -> None:
        self.cfg = cfg
        self._rows: dict[int, int] = {}
        self.n: Int64[np.ndarray, " V"] = np.zeros(0, dtype=np.int64)
        self.sum: Float64[np.ndarray, "V 3"] = np.zeros((0, 3))
        self.outer: Float64[np.ndarray, "V 3 3"] = np.zeros((0, 3, 3))
        self.is_plane: Bool[np.ndarray, " V"] = np.zeros(0, dtype=bool)
        self.normal: Float64[np.ndarray, "V 3"] = np.zeros((0, 3))
        self.centre: Float64[np.ndarray, "V 3"] = np.zeros((0, 3))
        self.keys: Int64[np.ndarray, " V"] = np.zeros(0, dtype=np.int64)

    @property
    def n_voxels(self) -> int:
        return len(self._rows)

    def _grow(self, extra: int) -> None:
        v = self.n_voxels
        need = v + extra
        if need <= self.n.shape[0]:
            return
        cap = max(need, 2 * self.n.shape[0], 1024)

        def pad(a: np.ndarray) -> np.ndarray:
            out = np.zeros((cap, *a.shape[1:]), dtype=a.dtype)
            out[: a.shape[0]] = a
            return out

        self.n = pad(self.n)
        self.sum = pad(self.sum)
        self.outer = pad(self.outer)
        self.is_plane = pad(self.is_plane)
        self.normal = pad(self.normal)
        self.centre = pad(self.centre)
        self.keys = pad(self.keys)

    def rows_of(
        self, keys: Int64[np.ndarray, " N"], create: bool = False
    ) -> Int64[np.ndarray, " N"]:
        """Row of each key; -1 for unknown keys unless ``create``."""
        uniq, inverse = np.unique(np.asarray(keys, dtype=np.int64), return_inverse=True)
        if create:
            self._grow(uniq.shape[0])
        rows = np.empty(uniq.shape[0], dtype=np.int64)
        for i, k in enumerate(uniq.tolist()):
            r = self._rows.get(k)
            if r is None:
                if create:
                    r = len(self._rows)
                    self._rows[k] = r
                    self.keys[r] = k
                else:
                    r = -1
            rows[i] = r
        return rows[inverse.ravel()]

    def insert(self, x: Float64[np.ndarray, "N 3"]) -> Int64[np.ndarray, " T"]:
        """Add points (m, W) and refit the planes of the touched voxels; return their rows."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        rows = self.rows_of(voxel_keys(x, self.cfg.voxel_m), create=True)
        touched, inv = np.unique(rows, return_inverse=True)
        inv = inv.ravel()
        cnt = np.bincount(inv, minlength=touched.shape[0])
        s = np.stack([np.bincount(inv, x[:, c], touched.shape[0]) for c in range(3)], axis=-1)
        xx = x[:, :, None] * x[:, None, :]
        o = np.stack(
            [np.bincount(inv, xx[:, i, j], touched.shape[0]) for i in range(3) for j in range(3)],
            axis=-1,
        ).reshape(-1, 3, 3)
        self.n[touched] += cnt
        self.sum[touched] += s
        self.outer[touched] += o
        self._refit(touched)
        return touched

    def _refit(self, rows: Int64[np.ndarray, " T"]) -> None:
        """eq:init-planarity on the given rows."""
        n = self.n[rows].astype(np.float64)
        mean = self.sum[rows] / n[:, None]
        cov = self.outer[rows] / n[:, None, None] - mean[:, :, None] * mean[:, None, :]
        cov = 0.5 * (cov + np.swapaxes(cov, 1, 2))
        lam, vec = np.linalg.eigh(cov)  # ascending
        lam = np.maximum(lam, 0.0)
        ext = self.cfg.voxel_m * self.cfg.min_extent_fraction
        plane = (
            (self.n[rows] >= self.cfg.min_points)
            & (np.sqrt(lam[:, 0]) < self.cfg.max_thickness_m)
            & (lam[:, 1] > ext * ext)
        )
        self.is_plane[rows] = plane
        self.normal[rows] = vec[:, :, 0]
        self.centre[rows] = mean

    def planes_at(
        self, x: Float64[np.ndarray, "N 3"]
    ) -> tuple[Bool[np.ndarray, " N"], Float64[np.ndarray, "N 3"], Float64[np.ndarray, "N 3"]]:
        """For points (m, W): whether their voxel is a plane, its normal and centre."""
        rows = self.rows_of(voxel_keys(x, self.cfg.voxel_m))
        if self.n_voxels == 0:
            z = np.zeros((rows.shape[0], 3))
            return np.zeros(rows.shape, dtype=bool), z, z.copy()
        known = rows >= 0
        r = np.where(known, rows, 0)
        return known & self.is_plane[r], self.normal[r], self.centre[r]

    def arrays(self) -> dict[str, np.ndarray | np.float64]:
        """The map's statistics for saving (warm start): keys, n, sum, outer."""
        v = self.n_voxels
        return {
            "voxel_m": np.float64(self.cfg.voxel_m),
            "keys": self.keys[:v].copy(),
            "n": self.n[:v].copy(),
            "sum": self.sum[:v].copy(),
            "outer": self.outer[:v].copy(),
        }
