"""Triangle-mesh primitives, a PLY writer and an Open3D ray caster (sec:synthetic, Scenes).

Meshes are plain NumPy arrays (vertices float64 (V, 3), triangles int64 (T, 3)), so
geometry is built and tested without Open3D; Open3D is used only to ray cast.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jaxtyping import Float32, Float64, Int64

from twinlidar import _libs


@dataclass(frozen=True)
class Mesh:
    """A triangle mesh. vertices (m), shape (V, 3); triangles, shape (T, 3)."""

    vertices: Float64[np.ndarray, "V 3"]
    triangles: Int64[np.ndarray, "T 3"]


@dataclass(frozen=True)
class Part:
    """A mesh with its surface properties.

    Attributes:
        name: label used in the fault manifest and plots.
        mesh: geometry in the part's own frame.
        reflectivity: diffuse reflectivity in [0, 1]; sets intensity and maximum range.
        return_probability: fraction of rays that return; 1 for opaque surfaces,
            0.1 for glass (sec:synthetic, Scenes); the rest pass through.
    """

    name: str
    mesh: Mesh
    reflectivity: float
    return_probability: float = 1.0


def merge(meshes: list[Mesh]) -> Mesh:
    """Concatenate meshes into one."""
    verts: list[Float64[np.ndarray, "V 3"]] = []
    tris: list[Int64[np.ndarray, "T 3"]] = []
    base = 0
    for m in meshes:
        verts.append(m.vertices)
        tris.append(m.triangles + base)
        base += m.vertices.shape[0]
    return Mesh(np.concatenate(verts), np.concatenate(tris))


def box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Mesh:
    """Axis-aligned box between corners lo and hi (m)."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # bottom
            [4, 5, 6],
            [4, 6, 7],  # top
            [0, 1, 5],
            [0, 5, 4],  # y0
            [2, 3, 7],
            [2, 7, 6],  # y1
            [1, 2, 6],
            [1, 6, 5],  # x1
            [3, 0, 4],
            [3, 4, 7],  # x0
        ],
        dtype=np.int64,
    )
    return Mesh(v, f)


def quad(corners: Float64[np.ndarray, "4 3"]) -> Mesh:
    """A planar quadrilateral (two triangles) through four corners in order."""
    return Mesh(
        np.asarray(corners, dtype=np.float64), np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    )


def _frame(axis: Float64[np.ndarray, "3"]) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to ``axis`` and to each other."""
    a = axis / np.linalg.norm(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, ref)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def cylinder(
    a: tuple[float, float, float] | Float64[np.ndarray, "3"],
    b: tuple[float, float, float] | Float64[np.ndarray, "3"],
    radius: float,
    segments: int = 24,
) -> Mesh:
    """Closed cylinder of the given radius (m) from point a to point b."""
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    u, w = _frame(pb - pa)
    ang = 2.0 * np.pi * np.arange(segments) / segments
    ring = radius * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w)
    v = np.concatenate([pa + ring, pb + ring, pa[None], pb[None]])
    i = np.arange(segments)
    j = (i + 1) % segments
    ca, cb = 2 * segments, 2 * segments + 1
    side = np.concatenate([np.c_[i, j, segments + j], np.c_[i, segments + j, segments + i]])
    caps = np.concatenate(
        [
            np.c_[np.full(segments, ca), j, i],
            np.c_[np.full(segments, cb), segments + i, segments + j],
        ]
    )
    return Mesh(v, np.concatenate([side, caps]).astype(np.int64))


def sphere(
    centre: tuple[float, float, float] | Float64[np.ndarray, "3"], radius: float, n: int = 16
) -> Mesh:
    """UV sphere (m)."""
    c = np.asarray(centre, dtype=np.float64)
    th = np.linspace(0.0, np.pi, n + 1)[1:-1]
    ph = 2.0 * np.pi * np.arange(2 * n) / (2 * n)
    tt, pp = np.meshgrid(th, ph, indexing="ij")  # rows: polar angle, columns: azimuth
    ring = np.stack([np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp), np.cos(tt)], axis=-1)
    body = (c + radius * ring).reshape(-1, 3)
    up = np.array([0.0, 0.0, radius])
    v = np.concatenate([body, (c + up)[None], (c - up)[None]])
    m = 2 * n
    rows = n - 1
    tris: list[Int64[np.ndarray, "K 3"]] = []
    k = np.arange(m)
    kn = (k + 1) % m
    for r in range(rows - 1):
        a0, a1 = r * m + k, r * m + kn
        b0, b1 = (r + 1) * m + k, (r + 1) * m + kn
        tris.append(np.c_[a0, b0, b1])
        tris.append(np.c_[a0, b1, a1])
    top, bot = rows * m, rows * m + 1
    tris.append(np.c_[np.full(m, top), kn, k])
    last = (rows - 1) * m
    tris.append(np.c_[np.full(m, bot), last + k, last + kn])
    return Mesh(v, np.concatenate(tris).astype(np.int64))


def heightfield(
    x: Float64[np.ndarray, " NX"], y: Float64[np.ndarray, " NY"], z: Float64[np.ndarray, "NY NX"]
) -> Mesh:
    """Regular-grid terrain z(y, x) (m), two triangles per cell."""
    gx, gy = np.meshgrid(x, y)
    v = np.c_[gx.ravel(), gy.ravel(), z.ravel()]
    nx, ny = int(x.shape[0]), int(y.shape[0])
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
    a = (j * nx + i).ravel()
    b, c, d = a + 1, a + nx + 1, a + nx
    return Mesh(v, np.concatenate([np.c_[a, b, c], np.c_[a, c, d]]).astype(np.int64))


def write_ply(path: Path, mesh: Mesh) -> None:
    """Write a binary little-endian PLY (vertices float32, faces uint8 + int32 x 3)."""
    v = mesh.vertices.astype("<f4")
    f = np.zeros(mesh.triangles.shape[0], dtype=[("n", "u1"), ("i", "<i4", (3,))])
    f["n"] = 3
    f["i"] = mesh.triangles
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {v.shape[0]}\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {f.shape[0]}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    with path.open("wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(v.tobytes())
        fh.write(f.tobytes())


@dataclass(frozen=True)
class Hits:
    """Ray-cast results for N rays.

    Attributes:
        t: distance along the (unit) ray to the hit (m), inf for none, shape (N,).
        part: index of the hit part, -1 for none, shape (N,).
        cos_incidence: |n . d| at the hit (0 for none), shape (N,).
    """

    t: Float64[np.ndarray, " N"]
    part: Int64[np.ndarray, " N"]
    cos_incidence: Float64[np.ndarray, " N"]


class Caster:
    """Open3D ray caster over a list of parts, all in one frame."""

    def __init__(self, parts: list[Part]) -> None:
        o3d = _libs.open3d()
        self.parts = parts
        self._scene = o3d.t.geometry.RaycastingScene()
        self._gid_to_part: dict[int, int] = {}
        for i, p in enumerate(parts):
            gid = int(
                self._scene.add_triangles(
                    o3d.core.Tensor(p.mesh.vertices.astype(np.float32)),
                    o3d.core.Tensor(p.mesh.triangles.astype(np.uint32)),
                )
            )
            self._gid_to_part[gid] = i
        lut = np.full(max(self._gid_to_part, default=-1) + 2, -1, dtype=np.int64)
        for g, i in self._gid_to_part.items():
            lut[g] = i
        self._lut = lut

    def cast(self, origins: Float64[np.ndarray, "N 3"], dirs: Float64[np.ndarray, "N 3"]) -> Hits:
        """Cast unit rays from ``origins`` along ``dirs`` (both in the parts' frame)."""
        n = origins.shape[0]
        if n == 0 or not self.parts:
            return Hits(
                np.full(n, np.inf), np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=np.float64)
            )
        o3d = _libs.open3d()
        rays: Float32[np.ndarray, "N 6"] = np.concatenate([origins, dirs], axis=1).astype(
            np.float32
        )
        res = self._scene.cast_rays(o3d.core.Tensor(rays))
        t = np.asarray(res["t_hit"].numpy(), dtype=np.float64)
        gid = np.asarray(res["geometry_ids"].numpy(), dtype=np.int64)
        nrm = np.asarray(res["primitive_normals"].numpy(), dtype=np.float64)
        hit = np.isfinite(t)
        part = np.where(hit, self._lut[np.where(hit, gid, -1)], -1)
        cos = np.abs(np.einsum("ij,ij->i", nrm, dirs))
        return Hits(np.where(hit, t, np.inf), part, np.where(hit, cos, 0.0))
