"""The four synthetic scenes and their walking loops (sec:synthetic, Scenes and Trajectories).

World frame W: z up, floor (or mean terrain) at z = 0. Every scene carries a closed
walking path (x, y) that keeps the operator clear of the furniture, and a ground
height function for that path.

1. ``room``: a furnished room 6 x 5 x 3 m with boxes and a cylinder.
2. ``corridor``: a long corridor (25 x 2 x 2.6 m), degenerate along its axis.
3. ``clutter``: the room with many small objects, a railing and a glass pane that
   returns 10% of rays.
4. ``outdoor``: a terrain patch with tree proxies (thin trunks and random-leaf clusters).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64

from twinlidar.synthetic.meshes import Mesh, Part, box, cylinder, heightfield, merge, quad

SCENES: tuple[str, ...] = ("room", "corridor", "clutter", "outdoor")

ROOM_LO = (-3.0, -2.5, 0.0)
ROOM_HI = (3.0, 2.5, 3.0)
GLASS_RETURN_PROBABILITY = 0.1  # sec:synthetic, Scenes (3)


@dataclass(frozen=True)
class MovingBox:
    """A box crossing the scene at constant speed, back and forth along a segment.

    Attributes:
        part: the box, centred on its own origin.
        start: one end of the centre's path (m, W), shape (3,).
        end: the other end (m, W), shape (3,).
    """

    part: Part
    start: Float64[np.ndarray, "3"]
    end: Float64[np.ndarray, "3"]

    def centre(self, t_s: Float64[np.ndarray, " N"], speed_m_s: float) -> np.ndarray:
        """Centre (m, W) at times t_s (s after the first sample), shape (N, 3)."""
        length = float(np.linalg.norm(self.end - self.start))
        x = np.mod(np.asarray(t_s, dtype=np.float64) * speed_m_s, 2.0 * length)
        frac = np.where(x <= length, x, 2.0 * length - x) / length  # triangle wave
        return self.start + frac[:, None] * (self.end - self.start)


@dataclass(frozen=True)
class Scene:
    """A static scene with its walking loop.

    Attributes:
        name: one of SCENES.
        parts: static meshes in W.
        path_xy: closed walking loop (m), shape (K, 2); the last point joins the first.
        terrain: (amplitude m, kx, ky, phase) rows of the ground height
            z = sum a sin(kx x + ky y + phase); empty for a flat floor.
        moving: the moving object, if the scene has a place for one.
    """

    name: str
    parts: tuple[Part, ...]
    path_xy: Float64[np.ndarray, "K 2"]
    terrain: Float64[np.ndarray, "J 4"]
    moving: MovingBox | None

    def ground(self, xy: Float64[np.ndarray, "N 2"]) -> Float64[np.ndarray, " N"]:
        """Ground height (m) under the points xy."""
        pts = np.asarray(xy, dtype=np.float64)
        if self.terrain.shape[0] == 0:
            return np.zeros(int(pts.shape[0]), dtype=np.float64)
        tr = self.terrain
        arg = pts[:, :1] * tr[:, 1] + pts[:, 1:2] * tr[:, 2] + tr[:, 3]
        return np.asarray(np.sin(arg) @ tr[:, 0], dtype=np.float64)

    def static_mesh(self) -> Mesh:
        """All static parts merged (the ground-truth mesh)."""
        return merge([p.mesh for p in self.parts])


def _ellipse(cx: float, cy: float, ax: float, ay: float, n: int = 720) -> np.ndarray:
    a = 2.0 * np.pi * np.arange(n) / n
    return np.c_[cx + ax * np.cos(a), cy + ay * np.sin(a)]


def _stadium(x0: float, x1: float, half_width: float, n: int = 2000) -> np.ndarray:
    """Out along y = -w, U-turn, back along y = +w, U-turn: a closed loop."""
    r = half_width
    straight = x1 - x0
    perim = 2.0 * straight + 2.0 * np.pi * r
    s = perim * np.arange(n) / n
    out = np.zeros((n, 2))
    for i, si in enumerate(s):  # small fixed n: a closed-form polyline, not per-point data
        if si < straight:
            out[i] = (x0 + si, -r)
        elif si < straight + np.pi * r:
            a = (si - straight) / r - np.pi / 2.0
            out[i] = (x1 + r * np.cos(a), r * np.sin(a))
        elif si < 2.0 * straight + np.pi * r:
            out[i] = (x1 - (si - straight - np.pi * r), r)
        else:
            a = (si - 2.0 * straight - np.pi * r) / r + np.pi / 2.0
            out[i] = (x0 + r * np.cos(a), r * np.sin(a))
    return out


def _shell(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> list[Part]:
    """Floor, ceiling and walls of a closed room (seen from inside)."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    c = np.array
    return [
        Part("floor", quad(c([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]])), 0.3),
        Part("ceiling", quad(c([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])), 0.8),
        Part(
            "walls",
            merge(
                [
                    quad(c([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]])),
                    quad(c([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]])),
                    quad(c([[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]])),
                    quad(c([[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]])),
                ]
            ),
            0.7,
        ),
    ]


def _furniture() -> list[Part]:
    """Room furniture, clear of the walking ellipse (|x| <= 1.4, |y| <= 1.0)."""
    return [
        Part("table", box((1.7, -2.2, 0.0), (2.7, -1.4, 0.75)), 0.4),
        Part("cabinet", box((-3.0, 1.0, 0.0), (-2.5, 2.0, 2.0)), 0.5),
        Part("crate", box((-2.7, -2.4, 0.0), (-2.2, -1.9, 0.5)), 0.6),
        Part("pillar", cylinder((2.3, 1.7, 0.0), (2.3, 1.7, 1.0), 0.25), 0.5),
    ]


def _room_path() -> np.ndarray:
    return _ellipse(0.0, 0.0, 1.4, 1.0)


def _room_moving() -> MovingBox:
    # Crosses the room along y = 1.6, between the cabinet and the pillar.
    return MovingBox(
        Part("moving_box", box((-0.2, -0.2, 0.0), (0.2, 0.2, 1.2)), 0.5),
        np.array([-1.8, 1.6, 0.0]),
        np.array([1.6, 1.6, 0.0]),
    )


def _clutter_objects(rng: np.random.Generator, path: np.ndarray) -> list[Part]:
    """Small boxes and cylinders on the floor away from the path, and on the table."""
    meshes: list[Mesh] = []
    placed = 0
    while placed < 30:
        x, y = rng.uniform(-2.8, 2.8), rng.uniform(-2.3, 2.3)
        if np.min(np.hypot(path[:, 0] - x, path[:, 1] - y)) < 0.6:
            continue
        if -2.25 <= x <= 2.25 and 1.3 <= y <= 1.9:  # keep the moving box's lane free
            continue
        if x < -2.1 and y > -1.6 and y < 0.6:  # behind the railing: keep the rail line clear
            continue
        s = rng.uniform(0.08, 0.3)
        if rng.random() < 0.5:
            meshes.append(box((x - s / 2, y - s / 2, 0.0), (x + s / 2, y + s / 2, s)))
        else:
            meshes.append(cylinder((x, y, 0.0), (x, y, rng.uniform(0.1, 0.4)), s / 3, 12))
        placed += 1
    for _ in range(6):  # on the table top (z = 0.75)
        x, y = rng.uniform(1.8, 2.6), rng.uniform(-2.1, -1.5)
        s = rng.uniform(0.05, 0.15)
        meshes.append(box((x - s / 2, y - s / 2, 0.75), (x + s / 2, y + s / 2, 0.75 + s)))
    return [Part("clutter", merge(meshes), 0.5)]


def _railing() -> Part:
    """Posts every 0.5 m along x = -2.0, y in [-1.5, 0.5], with a top rail at 1.0 m."""
    ys = np.arange(-1.5, 0.51, 0.5)
    posts = [cylinder((-2.0, y, 0.0), (-2.0, y, 1.0), 0.02, 12) for y in ys]
    rail = cylinder((-2.0, -1.5, 1.0), (-2.0, 0.5, 1.0), 0.025, 12)
    return Part("railing", merge([*posts, rail]), 0.6)


def _glass() -> Part:
    """A vertical glass pane across x = 2.2, y in [-0.9, 0.9], z in [0, 2.2]."""
    c = np.array([[2.2, -0.9, 0.0], [2.2, 0.9, 0.0], [2.2, 0.9, 2.2], [2.2, -0.9, 2.2]])
    return Part("glass", quad(c), 0.1, GLASS_RETURN_PROBABILITY)


def _outdoor(rng: np.random.Generator) -> tuple[list[Part], np.ndarray, np.ndarray]:
    """Terrain 40 x 40 m with 14 trees clear of a 5 m-radius walking circle."""
    terrain = np.c_[
        rng.uniform(0.05, 0.15, 6),
        rng.uniform(-0.6, 0.6, 6),
        rng.uniform(-0.6, 0.6, 6),
        rng.uniform(0.0, 2.0 * np.pi, 6),
    ]
    xs = np.arange(-20.0, 20.01, 0.5)
    gx, gy = np.meshgrid(xs, xs)
    a, kx, ky, ph = (terrain[:, i] for i in range(4))
    z = np.sin(gx[..., None] * kx + gy[..., None] * ky + ph) @ a
    parts = [Part("terrain", heightfield(xs, xs, z), 0.2)]

    def ground(x: float, y: float) -> float:
        return float(np.sin(x * kx + y * ky + ph) @ a)

    trunks: list[Mesh] = []
    leaves: list[Mesh] = []
    n_tree = 0
    while n_tree < 14:
        x, y = rng.uniform(-16.0, 16.0, 2)
        if abs(np.hypot(x, y) - 5.0) < 2.0:
            continue
        g = ground(float(x), float(y))
        h = rng.uniform(3.0, 5.0)
        trunks.append(cylinder((x, y, g - 0.2), (x, y, g + h), rng.uniform(0.1, 0.2), 12))
        # Random-leaf cluster: small random triangles inside a sphere at the crown.
        n_leaf = 400
        c = np.array([x, y, g + h])
        d = rng.normal(size=(n_leaf, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        centres = c + d * (1.5 * rng.random(n_leaf) ** (1 / 3))[:, None]
        v = centres[:, None, :] + rng.uniform(-0.08, 0.08, (n_leaf, 3, 3))
        leaves.append(
            Mesh(v.reshape(-1, 3), np.arange(3 * n_leaf, dtype=np.int64).reshape(n_leaf, 3))
        )
        n_tree += 1
    parts += [Part("trunks", merge(trunks), 0.3), Part("leaves", merge(leaves), 0.4)]
    return parts, _ellipse(0.0, 0.0, 5.0, 5.0, 1440), terrain


def build_scene(name: str, seed: int) -> Scene:
    """Build a scene; random layouts (clutter, outdoor) depend only on ``seed``."""
    rng = np.random.default_rng([seed, SCENES.index(name) if name in SCENES else 99])
    no_terrain = np.zeros((0, 4))
    if name == "room":
        return Scene(
            name,
            tuple(_shell(ROOM_LO, ROOM_HI) + _furniture()),
            _room_path(),
            no_terrain,
            _room_moving(),
        )
    if name == "corridor":
        return Scene(
            name,
            tuple(_shell((-2.0, -1.0, 0.0), (23.0, 1.0, 2.6))),
            _stadium(0.0, 15.0, 0.35),
            no_terrain,
            None,
        )
    if name == "clutter":
        path = _room_path()
        parts = _shell(ROOM_LO, ROOM_HI) + _furniture()
        parts += [*_clutter_objects(rng, path), _railing(), _glass()]
        return Scene(name, tuple(parts), path, no_terrain, _room_moving())
    if name == "outdoor":
        parts, path, terrain = _outdoor(rng)
        return Scene(name, tuple(parts), path, terrain, None)
    raise ValueError(f"unknown scene {name!r}; expected one of {SCENES}")


def path_length(path_xy: Float64[np.ndarray, "K 2"]) -> float:
    """Length (m) of the closed loop."""
    d = np.diff(np.vstack([path_xy, path_xy[:1]]), axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def path_at(
    path_xy: Float64[np.ndarray, "K 2"], s: Float64[np.ndarray, " N"]
) -> tuple[Float64[np.ndarray, "N 2"], Float64[np.ndarray, " N"]]:
    """Point (m) and heading (rad, unwrapped along s) at arc lengths s around the loop."""
    closed = np.vstack([path_xy, path_xy[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    total = cum[-1]
    s = np.asarray(s, dtype=np.float64)
    laps = np.floor(s / total)
    sm = s - laps * total
    xy = np.c_[np.interp(sm, cum, closed[:, 0]), np.interp(sm, cum, closed[:, 1])]
    d = np.diff(closed, axis=0)
    raw = np.arctan2(d[:, 1], d[:, 0])
    head = np.asarray(np.unwrap(raw), dtype=np.float64)
    # Total turning over one lap (+-2 pi for a simple loop), including the closing step.
    closing = (raw[0] - head[-1] + np.pi) % (2 * np.pi) - np.pi
    lap_turn = float(head[-1] + closing - head[0])
    mid = 0.5 * (cum[:-1] + cum[1:])
    heading = np.asarray(np.interp(sm, mid, head) + laps * lap_turn, dtype=np.float64)
    return xy, heading
