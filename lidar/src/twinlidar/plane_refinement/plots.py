"""Figures to validate and interpret plane refinement (not part of the spec).

* ``trajectory.png``: the path from above, before and after; with truth, position and
  rotation error over time, else the correction over time;
* ``planes.png``: the voxel plane model, one patch per occupied sub-cell, coloured by
  thickness over the thickness the noise model predicts (1 = pure sensor noise);
* ``thickness.png``: distribution of that ratio before and after, and the largest knot
  update of every outer round;
* ``labels.png``: returns from above by label;
* ``reconstruction.png``: what the stage passes on to meshing (Chapter 10), the planes and
  the non-planar returns, with truth also the planes' distance from the true surface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
from jaxtyping import Bool, Float64, Int64

from twinlidar import _libs
from twinlidar.conventions import so3_exp, so3_log
from twinlidar.plane_refinement.config import PlaneRefinementConfig
from twinlidar.plane_refinement.freespace import support_cells
from twinlidar.plane_refinement.refine import (
    DYNAMIC,
    MISPLACED,
    NON_PLANAR,
    OUTLIER,
    PLANAR,
    RefinementResult,
    initial_state,
)
from twinlidar.plane_refinement.residuals import place_returns
from twinlidar.plane_refinement.stage import RefinementInput
from twinlidar.plane_refinement.voxels import NoiseModel, PlaneMap, build_leaves
from twinlidar.trajectory.io import load_trajectory
from twinlidar.trajectory.spline import Spline, evaluate

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BEFORE, AFTER, TRUTH = "#f47230", "#257de0", "#191919"
FLAGGED, WITHHELD = "#f47230", "#257de0"
DPI = 130


def trajectory_error(
    estimate: Spline, truth: Spline, t_ns: Int64[np.ndarray, " T"]
) -> tuple[Float64[np.ndarray, " T"], Float64[np.ndarray, " T"], Spline]:
    """Position (m) and rotation (deg) error after the best yaw and shift of the truth.

    Yaw and position are the gauge (eq:gauge-prior); roll and pitch are not aligned because
    gravity makes them observable. Also returns the truth moved into the estimate's frame.
    """
    a, b = evaluate(estimate, t_ns), evaluate(truth, t_ns)
    # Yaw maximising sum tr(R_a^T Rz(yaw) R_b).
    m = np.einsum("nij,nkj->ik", a.r, b.r)
    yaw = float(np.arctan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1]))
    rz = so3_exp(np.array([[0.0, 0.0, yaw]]))[0]
    shift = (a.p - b.p @ rz.T).mean(axis=0)
    pos = np.linalg.norm(a.p - b.p @ rz.T - shift, axis=1)
    rot = np.degrees(np.linalg.norm(so3_log(np.swapaxes(a.r, 1, 2) @ (rz @ b.r)), axis=1))
    moved = Spline(truth.t0_ns, truth.dt_ns, rz @ truth.r, truth.p @ rz.T + shift)
    return pos, rot, moved


def _figure(size: tuple[float, float]) -> Any:  # Any: matplotlib has no usable stubs
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    return cast(Any, plt).figure(figsize=size, dpi=DPI, facecolor="white")


def _style(ax: Any, title: str, xlabel: str, ylabel: str) -> None:  # Any: matplotlib axes
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _save(fig: Any, path: Path) -> Path:  # Any: matplotlib figure
    fig.savefig(path, bbox_inches="tight")
    fig.clear()
    return path


def plot_trajectory(path: Path, before: Spline, after: Spline, truth: Spline | None) -> Path:
    """Paths from above, and error (or correction) over time."""
    t0 = max(before.t_start_ns, after.t_start_ns)
    t1 = min(before.t_end_ns, after.t_end_ns)
    if truth is not None:
        t0, t1 = max(t0, truth.t_start_ns), min(t1, truth.t_end_ns)
    t = np.arange(t0, t1, 20_000_000, dtype=np.int64)
    s = (t - t0) * 1e-9
    fig = _figure((13.0, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.35], hspace=0.42, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    ax_p, ax_r = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    series: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    if truth is not None:
        _, _, moved = trajectory_error(after, truth, t)
        p = evaluate(moved, t).p
        ax.plot(p[:, 0], p[:, 1], color=TRUTH, lw=3.0, alpha=0.25, label="truth")
        for name, colour, sp in (("start", BEFORE, before), ("refined", AFTER, after)):
            pos, rot, _ = trajectory_error(sp, truth, t)
            series.append((name, colour, pos, rot))
        what = "error"
    else:
        a, b = evaluate(before, t), evaluate(after, t)
        rot = np.linalg.norm(so3_log(np.swapaxes(a.r, 1, 2) @ b.r), axis=1)
        series.append(
            ("refined - start", AFTER, np.linalg.norm(b.p - a.p, axis=1), np.degrees(rot))
        )
        what = "correction"
    for name, colour, sp in (("start", BEFORE, before), ("refined", AFTER, after)):
        p = evaluate(sp, t).p
        ax.plot(p[:, 0], p[:, 1], color=colour, lw=1.3, label=name)
    ax.set_aspect("equal")
    _style(ax, "Path of the body frame, from above", "x (m)", "y (m)")
    ax.legend(fontsize=8, frameon=False, loc="best")
    for name, colour, pos, rot in series:
        rms_p = float(np.sqrt(np.mean(pos**2)))
        rms_r = float(np.sqrt(np.mean(rot**2)))
        ax_p.plot(
            s,
            pos * 1e3,
            color=colour,
            lw=1.3,
            label=f"{name}: RMS {rms_p * 1e3:.2f}, max {pos.max() * 1e3:.2f} mm",
        )
        ax_r.plot(
            s, rot, color=colour, lw=1.3, label=f"{name}: RMS {rms_r:.3f}, max {rot.max():.3f} deg"
        )
    aligned = " (yaw and shift aligned)" if truth is not None else ""
    _style(ax_p, f"Position {what}{aligned}", "", "mm")
    _style(ax_r, f"Rotation {what}{aligned}", "time (s)", "deg")
    for a in (ax_p, ax_r):
        a.set_ylim(0.0, a.get_ylim()[1] * 1.35)  # room for the legend above the lines
        a.legend(fontsize=8, frameon=False, loc="upper left", ncols=2)
    return _save(fig, path)


def _patches(
    pmap: PlaneMap, x: Float64[np.ndarray, "N 3"], cell_m: float
) -> tuple[Float64[np.ndarray, "C 4 3"], Int64[np.ndarray, " C"]]:
    """A square on the plane for every occupied sub-cell, and its leaf."""
    keys = support_cells(pmap, x, cell_m)
    v = keys >> 18
    idx = np.stack([(keys >> 12) & 63, (keys >> 6) & 63, keys & 63], axis=1)
    c = pmap.lo[v] + (idx + 0.5) * cell_m
    n = pmap.normal[v]
    c = c - np.einsum("ni,ni->n", c - pmap.centre[v], n)[:, None] * n
    e = np.eye(3)[np.argmin(np.abs(n), axis=1)]
    a = np.cross(n, e)
    a *= 0.5 * cell_m / np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(n, a)
    quads = np.stack([c - a - b, c + a - b, c + a + b, c - a + b], axis=1)
    return quads, v.astype(np.int64)


def plot_planes(
    path: Path, pmap: PlaneMap, x: Float64[np.ndarray, "N 3"], cell_m: float, traj: Spline
) -> Path:
    """The plane model in perspective and from above, without what lies above the sensor's
    path if it is horizontal (the ceiling)."""
    from matplotlib import colormaps, colors
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # pyright: ignore[reportMissingTypeStubs]

    quads, v = _patches(pmap, x, cell_m)
    p = evaluate(traj, np.arange(traj.t_start_ns, traj.t_end_ns, 50_000_000, dtype=np.int64)).p
    ceiling = (np.abs(pmap.normal[:, 2]) > 0.9) & (pmap.centre[:, 2] > p[:, 2].max())
    keep = ~ceiling[v]
    quads, v = quads[keep], v[keep]
    ratio = pmap.rms / pmap.expected_rms
    norm = colors.Normalize(0.9, 2.0)
    cmap = cast(Any, colormaps)["Blues"]  # Any: matplotlib colormap
    base = np.asarray(cmap(0.25 + 0.75 * np.clip(norm(ratio[v]), 0.0, 1.0)))
    light = 0.75 + 0.25 * np.abs(pmap.normal[v] @ np.array([0.37, 0.56, 0.74]))
    face = base.copy()
    face[:, :3] *= light[:, None]

    fig = _figure((14.0, 6.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.add_collection3d(Poly3DCollection(quads, facecolors=face, edgecolors="none"))
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color=FLAGGED, lw=1.2, zorder=10)
    lo, hi = quads.min(axis=(0, 1)), quads.max(axis=(0, 1))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 0.1))
    ax.view_init(elev=48, azim=-60)
    ax.set_title("Planar voxels (ceiling hidden), path in orange", fontsize=10, color=INK)
    ax.tick_params(labelsize=7, colors=MUTED)

    ax2 = fig.add_subplot(1, 2, 2)
    order = np.argsort(quads[:, :, 2].mean(axis=1), kind="stable")
    ax2.add_collection(
        PolyCollection(
            list(quads[order][:, :, :2]), facecolors=base[order], edgecolors=base[order], lw=0.8
        )
    )
    ax2.set_xlim(lo[0] - 0.1, hi[0] + 0.1)
    ax2.set_ylim(lo[1] - 0.1, hi[1] + 0.1)
    ax2.set_aspect("equal")
    _style(ax2, "From above", "x (m)", "y (m)")
    from matplotlib.cm import ScalarMappable

    shown = colors.LinearSegmentedColormap.from_list("b", cmap(np.linspace(0.25, 1.0, 64)))
    bar = fig.colorbar(ScalarMappable(norm, shown), ax=ax2, fraction=0.035, pad=0.02, extend="max")
    bar.set_label("thickness / expected from sensor noise", fontsize=8, color=MUTED)
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    return _save(fig, path)


def plot_thickness(path: Path, before: PlaneMap, after: PlaneMap, res: RefinementResult) -> Path:
    """Thickness over expectation before and after, and the convergence of the rounds."""
    fig = _figure((13.0, 4.0))
    ax = fig.add_subplot(1, 3, 1)
    bins = np.linspace(0.8, 2.0, 49)
    for name, colour, m in (("start", BEFORE, before), ("refined", AFTER, after)):
        q = np.minimum(m.rms / m.expected_rms, bins[-1] - 1e-9)
        ax.hist(
            q,
            bins=bins,
            histtype="step",
            color=colour,
            lw=1.8,
            label=f"{name}: pooled RMS {m.pooled_rms:.3f}, {m.n_leaves} voxels",
        )
    ax.axvline(1.0, color=MUTED, lw=0.8, ls=":")
    _style(ax, "Voxel thickness (last bin: 2 and more)", "thickness / expected", "voxels")
    ax.legend(fontsize=8, frameon=False)
    rounds = np.arange(len(res.rounds))
    roots = [r.root_m for r in res.rounds]
    for i, (name, unit, stop, y) in enumerate(
        (
            ("Largest knot shift per round", "mm", 1.0, [r.update_m * 1e3 for r in res.rounds]),
            ("Largest knot rotation per round", "deg", 0.01, [r.update_deg for r in res.rounds]),
        )
    ):
        a = fig.add_subplot(1, 3, 2 + i)
        a.plot(rounds, y, color=AFTER, lw=1.5, marker="o", ms=4)
        a.axhline(stop, color=MUTED, lw=0.8, ls=":")
        a.set_yscale("log")
        a.set_ylim(top=2.5 * max(y))  # room for the root sizes above the line
        _style(a, f"{name} (dotted: stop)", "outer round", unit)
        for k in range(len(roots)):
            if k == 0 or roots[k] != roots[k - 1]:
                a.axvline(k - 0.5, color=GRID, lw=1.0)
                a.annotate(
                    f"{roots[k]:g} m",
                    (k - 0.4, 0.97),
                    xycoords=("data", "axes fraction"),
                    fontsize=8,
                    color=MUTED,
                    va="top",
                )
    fig.tight_layout()
    return _save(fig, path)


def plot_labels(path: Path, res: RefinementResult, max_points: int = 150_000) -> Path:
    """Returns from above: planar inliers, the ones free space withheld, and the rest."""
    x, label = res.rays.x, res.label[res.index]
    rng = np.random.default_rng(0)
    fig = _figure((14.0, 5.0))
    panels = (
        ("Planar inliers", (PLANAR,), AFTER),
        ("Outliers and non-planar", (OUTLIER, NON_PLANAR), AFTER),
        ("Withheld by free space: dynamic, misplaced", (DYNAMIC, MISPLACED), FLAGGED),
    )
    lo, hi = np.percentile(x[:, :2], [0.05, 99.95], axis=0)
    grey = rng.choice(x.shape[0], min(max_points // 4, x.shape[0]), replace=False)
    for i, (title, codes, colour) in enumerate(panels):
        ax = fig.add_subplot(1, 3, i + 1)
        idx = np.flatnonzero(np.isin(label, codes))
        n = idx.shape[0]
        idx = rng.choice(idx, min(max_points, n), replace=False)
        ax.scatter(x[grey, 0], x[grey, 1], s=0.2, color="#d0d0d0", lw=0, rasterized=True)
        ax.scatter(x[idx, 0], x[idx, 1], s=0.8, color=colour, lw=0, alpha=0.5, rasterized=True)
        ax.set_xlim(lo[0] - 0.2, hi[0] + 0.2)
        ax.set_ylim(lo[1] - 0.2, hi[1] + 0.2)
        ax.set_aspect("equal")
        _style(
            ax,
            f"{title}\n{n} returns ({100 * n / label.shape[0]:.2f}%)",
            "x (m)",
            "y (m)" if i == 0 else "",
        )
    fig.tight_layout()
    return _save(fig, path)


def _true_surface(
    points_file: Path,
) -> tuple[Float64[np.ndarray, "N 3"], Bool[np.ndarray, " N"]]:
    """True point (m, W) of every return, and whether its surface stands still."""
    names = ["x_world", "y_world", "z_world", "label"]
    table = _libs.parquet().read_table(points_file, columns=names)
    xyz = np.stack([np.asarray(table[c].to_numpy(), dtype=np.float64) for c in names[:3]], axis=1)
    return xyz, np.asarray(table["label"].to_numpy() == 0, dtype=bool)


def surface_error(
    res: RefinementResult,
    truth: Spline,
    x_true: Float64[np.ndarray, "N 3"],
    still: Bool[np.ndarray, " N"],
) -> Float64[np.ndarray, " V"]:
    """Distance (m) of every plane from the true surface behind it.

    The mean over the plane's inliers of n^T (x_true - c), with the truth moved by the yaw
    and shift of :func:`trajectory_error`. NaN for planes with under 20 inliers on still
    surfaces.

    Args:
        res: the refinement.
        truth: true trajectory.
        x_true: noise-free point of every ingested return (m, true W).
        still: returns of surfaces that do not move, shape (N,).
    """
    sp = res.state.spline
    t = np.arange(
        max(sp.t_start_ns, truth.t_start_ns),
        min(sp.t_end_ns, truth.t_end_ns),
        20_000_000,
        dtype=np.int64,
    )
    _, _, moved = trajectory_error(sp, truth, t)
    rz = moved.r[0] @ truth.r[0].T
    shift = moved.p[0] - rz @ truth.p[0]
    use = (res.label[res.index] == PLANAR) & still[res.index]
    v = res.pmap.leaf[use]
    d = x_true[res.index[use]] @ rz.T + shift - res.pmap.centre[v]
    n = np.bincount(v, minlength=res.pmap.n_leaves)
    off = np.bincount(
        v, weights=np.einsum("ni,ni->n", d, res.pmap.normal[v]), minlength=res.pmap.n_leaves
    )
    return np.where(n >= 20, np.abs(off) / np.maximum(n, 1), np.nan)


def plot_reconstruction(
    path: Path,
    res: RefinementResult,
    cell_m: float,
    error: Float64[np.ndarray, " V"] | None,
    max_points: int = 60_000,
) -> Path:
    """Planes (grey) and non-planar returns (orange), in perspective and from above, without
    the ceiling; ``error`` is :func:`surface_error` (m), averaged over the area of all planes."""
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # pyright: ignore[reportMissingTypeStubs]

    pmap, traj = res.pmap, res.state.spline
    quads, v = _patches(pmap, res.rays.x, cell_m)
    on_area = None
    if error is not None:
        on_area = error[v]  # one value per patch, and every patch has the same area
        on_area = on_area[np.isfinite(on_area)]
    p = evaluate(traj, np.arange(traj.t_start_ns, traj.t_end_ns, 50_000_000, dtype=np.int64)).p
    ceiling = (np.abs(pmap.normal[:, 2]) > 0.9) & (pmap.centre[:, 2] > p[:, 2].max())
    top = float(pmap.centre[ceiling, 2].min()) - 0.15 if ceiling.any() else np.inf
    keep = ~ceiling[v]
    quads, v = quads[keep], v[keep]
    x = res.rays.x[res.label[res.index] == NON_PLANAR]
    x = x[x[:, 2] < top]
    shown = x[
        np.random.default_rng(0).choice(x.shape[0], min(max_points, x.shape[0]), replace=False)
    ]
    light = 0.62 + 0.3 * np.abs(pmap.normal[v] @ np.array([0.37, 0.56, 0.74]))
    face = np.repeat(light[:, None], 3, axis=1)

    fig = _figure((14.0, 6.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    ax.add_collection3d(Poly3DCollection(quads, facecolors=face, edgecolors="none", zorder=1))
    ax.scatter(
        shown[:, 0], shown[:, 1], shown[:, 2], s=0.6, color=FLAGGED, lw=0, alpha=0.6, zorder=2
    )
    lo, hi = quads.min(axis=(0, 1)), quads.max(axis=(0, 1))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 0.1))
    ax.view_init(elev=48, azim=-60)
    ax.tick_params(labelsize=7, colors=MUTED)
    ax.set_title(
        "Planes (grey) and non-planar returns (orange), ceiling hidden", fontsize=10, color=INK
    )

    ax2 = fig.add_subplot(1, 2, 2)
    order = np.argsort(quads[:, :, 2].mean(axis=1), kind="stable")
    ax2.add_collection(
        PolyCollection(
            list(quads[order][:, :, :2]), facecolors=face[order], edgecolors=face[order], lw=0.8
        )
    )
    ax2.scatter(shown[:, 0], shown[:, 1], s=0.8, color=FLAGGED, lw=0, alpha=0.6, rasterized=True)
    ax2.set_xlim(lo[0] - 0.1, hi[0] + 0.1)
    ax2.set_ylim(lo[1] - 0.1, hi[1] + 0.1)
    ax2.set_aspect("equal")
    title = "From above"
    if on_area is not None:
        title += (
            f". Planes to true surface: {np.sqrt(np.mean(on_area**2)) * 1e3:.2f} mm RMS by area, "
            f"95% within {np.percentile(on_area, 95) * 1e3:.2f} mm"
        )
    _style(ax2, title, "x (m)", "y (m)")
    return _save(fig, path)


def write_plots(
    out_dir: Path,
    inp: RefinementInput,
    res: RefinementResult,
    cfg: PlaneRefinementConfig,
    noise: NoiseModel,
    truth_file: Path | None = None,
) -> list[Path]:
    """Write all figures to ``out_dir``; ``truth_file`` is a synthetic session's
    ``truth/trajectory.npz``, with ``points.parquet`` beside it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    truth = load_trajectory(truth_file).spline if truth_file is not None else None
    start = initial_state(inp.initial)
    rays0 = place_returns(
        start.spline,
        inp.data.t_ns[res.index],
        inp.data.x_l[res.index].astype(np.float64),
        start.t_bl,
        start.delta_lb_s,
    )
    before = build_leaves(rays0, res.pmap.leaf >= 0, cfg.voxels.root_m[-1], cfg.voxels, noise)
    error = None
    if truth is not None and truth_file is not None:
        x_true, still = _true_surface(truth_file.parent / "points.parquet")
        error = surface_error(res, truth, x_true, still)
    return [
        plot_trajectory(out_dir / "trajectory.png", start.spline, res.state.spline, truth),
        plot_planes(
            out_dir / "planes.png", res.pmap, res.rays.x, cfg.free_space.subcell_m, res.state.spline
        ),
        plot_thickness(out_dir / "thickness.png", before, res.pmap, res),
        plot_labels(out_dir / "labels.png", res),
        plot_reconstruction(out_dir / "reconstruction.png", res, cfg.free_space.subcell_m, error),
    ]
