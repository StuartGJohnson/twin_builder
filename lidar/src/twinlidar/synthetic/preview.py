"""Preview images of a synthetic recording (README figures; not part of the spec).

Two figures per recording, both in the world frame using the truth trajectory:

* ``<name>_static.png``: the returns of the static start, i.e. what the sensor
  sees from one pose (about 5 horizontal revolutions);
* ``<name>_walk.png``: a subsample of every return of the walk, with the truth
  trajectory of the lidar drawn on top.

Each figure has a perspective view and a top view, coloured by height. Indoor
scenes are drawn without the ceiling so the inside is visible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
from jaxtyping import Float64

from twinlidar import _libs
from twinlidar.trajectory import evaluate, load_trajectory

INDOOR = ("room", "corridor", "clutter")
SENSOR_FIXED_COLOUR = "#d62728"


def _load(session: Path) -> dict[str, np.ndarray]:
    pq = _libs.parquet()
    pts = pq.read_table(session / "ingest" / "points.parquet")
    truth = pq.read_table(session / "truth" / "points.parquet")
    return {
        "t_ns": np.asarray(pts["t_ns"].to_numpy(), dtype=np.int64),
        "xyz": np.c_[
            np.asarray(pts["x"].to_numpy(), dtype=np.float64),
            np.asarray(pts["y"].to_numpy(), dtype=np.float64),
            np.asarray(pts["z"].to_numpy(), dtype=np.float64),
        ],
        "label": np.asarray(truth["label"].to_numpy(), dtype=np.int64),
    }


def world_points(
    session: Path, t_ns: np.ndarray, xyz_l: Float64[np.ndarray, "N 3"]
) -> tuple[np.ndarray, np.ndarray]:
    """Points in W via the truth trajectory (eq:point-world-spline), and lidar origins."""
    tr = load_trajectory(session / "truth" / "trajectory.npz")
    st = evaluate(tr.spline, t_ns + tr.delta_lb_ns)
    r_bl, p_bl = tr.t_bl[:3, :3], tr.t_bl[:3, 3]
    q = xyz_l @ r_bl.T + p_bl
    x_w = np.einsum("nij,nj->ni", st.r, q) + st.p
    o_w = np.einsum("nij,j->ni", st.r, p_bl) + st.p
    return x_w, o_w


def _panel(
    fig: object,
    pos: int,
    x: np.ndarray,
    colour: np.ndarray,
    sensor_fixed: np.ndarray,
    path: np.ndarray | None,
    perspective: bool,
    title: str,
    grid: tuple[int, int],
    clim: tuple[float, float],
) -> None:
    f = cast(Any, fig)  # Any: matplotlib's 3D axes are not typed
    lo, hi = x.min(axis=0), x.max(axis=0)
    style: dict[str, Any] = {  # Any: matplotlib keyword values
        "c": colour,
        "s": 0.3,
        "cmap": "viridis",
        "vmin": clim[0],
        "vmax": clim[1],
        "linewidths": 0,
    }
    if perspective:
        ax = f.add_subplot(*grid, pos, projection="3d")
        ax.scatter(x[:, 0], x[:, 1], x[:, 2], **style)
        if np.any(sensor_fixed):
            s = x[sensor_fixed]
            ax.scatter(s[:, 0], s[:, 1], s[:, 2], c=SENSOR_FIXED_COLOUR, s=0.4, linewidths=0)
        if path is not None:
            ax.plot(path[:, 0], path[:, 1], path[:, 2], color="k", lw=0.8)
        ax.set_box_aspect(np.maximum(hi - lo, 1e-3))
        ax.view_init(elev=35, azim=-60)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")
    else:
        ax = f.add_subplot(*grid, pos)
        order = np.argsort(x[:, 2])  # draw high points last
        style["c"] = colour[order]
        ax.scatter(x[order, 0], x[order, 1], **style)
        if np.any(sensor_fixed):
            s = x[sensor_fixed]
            ax.scatter(s[:, 0], s[:, 1], c=SENSOR_FIXED_COLOUR, s=0.4, linewidths=0)
        if path is not None:
            ax.plot(path[:, 0], path[:, 1], color="k", lw=0.8)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    ax.set_title(title, fontsize=9)


def _figure(
    out: Path,
    x: np.ndarray,
    sensor_fixed: np.ndarray,
    path: np.ndarray | None,
    suptitle: str,
    drop_ceiling: bool,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot

    plt: Any = pyplot  # Any: pyplot signatures carry untyped **kwargs

    keep = np.ones(x.shape[0], dtype=bool)
    note = ""
    if drop_ceiling:
        keep = x[:, 2] < x[:, 2].max() - 0.2
        note = " (ceiling removed)"
    x, sf = x[keep], sensor_fixed[keep]
    colour = x[:, 2]
    lo, hi = np.percentile(colour, [1.0, 99.0])
    clim = (float(lo), float(max(hi, lo + 1e-3)))
    ext = x.max(axis=0) - x.min(axis=0)
    elongated = ext[0] > 3.0 * ext[1] or ext[1] > 3.0 * ext[0]
    grid = (2, 1) if elongated else (1, 2)
    fig = plt.figure(figsize=(13, 9) if elongated else (13, 6), dpi=130)
    _panel(fig, 1, x, colour, sf, path, True, "perspective" + note, grid, clim)
    _panel(fig, 2, x, colour, sf, path, False, "top view, colour = height" + note, grid, clim)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def voxel_subsample(x: Float64[np.ndarray, "N 3"], voxel_m: float, max_points: int) -> np.ndarray:
    """Indices of one point per occupied voxel (the first in time), at most max_points.

    Even density in space, so surfaces near the path do not swamp the picture.
    """
    key = np.floor(x / voxel_m).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    first = np.sort(first)
    if first.shape[0] > max_points:
        rng = np.random.default_rng(0)
        first = np.sort(rng.choice(first, max_points, replace=False))
    return first


def write_previews(
    session: Path,
    out_dir: Path,
    name: str,
    static_s: float,
    max_points: int = 400_000,
    voxel_m: float | None = None,
) -> list[Path]:
    """Write the static-start and walk figures of one recording; returns their paths.

    ``voxel_m`` is the walk figure's thinning voxel (m); default 4 cm indoors, 10 cm outdoors.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    d = _load(session)
    t = d["t_ns"]
    x_w, o_w = world_points(session, t, d["xyz"])
    sf = d["label"] >= 2
    scene = name.split("_")[0]
    indoor = scene in INDOOR
    written: list[Path] = []

    stat = t < t[0] + round(static_s * 1e9)
    p1 = out_dir / f"{name}_static.png"
    _figure(
        p1,
        x_w[stat],
        sf[stat],
        o_w[stat][:1],
        f"{name}: static start, {int(stat.sum())} returns in {static_s:.1f} s from one pose",
        indoor,
    )
    written.append(p1)

    vox = voxel_m if voxel_m is not None else (0.04 if indoor else 0.1)
    sel = voxel_subsample(x_w, vox, max_points)
    tr = load_trajectory(session / "truth" / "trajectory.npz")
    tt = np.arange(int(t[0]), int(t[-1]), 20_000_000, dtype=np.int64)
    st = evaluate(tr.spline, tt + tr.delta_lb_ns)
    path = np.einsum("nij,j->ni", st.r, tr.t_bl[:3, 3]) + st.p
    p2 = out_dir / f"{name}_walk.png"
    dur = (t[-1] - t[0]) * 1e-9
    _figure(
        p2,
        x_w[sel],
        sf[sel],
        path,
        f"{name}: {dur:.0f} s walk, {t.shape[0]} returns, one per {vox * 100:.0f} cm voxel shown",
        indoor,
    )
    written.append(p2)
    return written
