"""Synthetic recording generator (spec Chapter 12, implementation box "synthetic data").

Writes, under ``<out_dir>``:

* ``ingest/``: the ingest-format files (points, imu, clouds, meta) that ingest
  would produce from a perfect recording, so later stages can start here;
* ``bag/``: optionally, an MCAP bag in the driver's message layout, so the ingest
  stage is tested too;
* ``truth/``: the ground-truth spline (Appendix A trajectory file), the static
  scene mesh (``scene.ply``), per-return truth aligned row by row with
  ``ingest/points.parquet``, the fault manifest and ``provenance.yaml``.

Times: the IMU clock is the reference (sec:clock-model). A return stamped t on
the lidar clock is cast at t + delta_LB (eq:clock-offset). With the hardware-clock
fault the bag's header stamps run at 1/scale of real time (sec:hw-clock); the
ingest files always hold the true host times.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Float32, Int64

from twinlidar import _libs
from twinlidar.config import to_dict
from twinlidar.conventions import se3_from_rt
from twinlidar.ingest.config import IngestConfig, load_ingest_config
from twinlidar.ingest.ordering import check_cloud_ordering
from twinlidar.provenance import write_provenance, write_yaml
from twinlidar.synthetic.bag import BagStreams, write_bag
from twinlidar.synthetic.config import SyntheticConfig
from twinlidar.synthetic.imu import ImuTruth, synthesise_imu
from twinlidar.synthetic.meshes import write_ply
from twinlidar.synthetic.motion import mount_rotation, rig_motion, truth_spline
from twinlidar.synthetic.operator import (
    BODY,
    LABEL_NAMES,
    MOVING,
    WORLD,
    body_parts,
    make_sway,
    rig_parts,
)
from twinlidar.synthetic.render import (
    Ghost,
    Layer,
    Rendered,
    ghost_offset,
    make_layer,
    render_chunk,
)
from twinlidar.synthetic.scan import scan_times
from twinlidar.synthetic.scenes import build_scene
from twinlidar.trajectory import Trajectory, save_trajectory

CHUNK = 200_000  # rays per render chunk


@dataclass(frozen=True)
class SyntheticResult:
    """Summary of a generator run."""

    out_dir: Path
    n_rays: int
    n_returns: int
    n_points: int  # after the ingest range filter
    n_imu: int
    n_clouds: int
    label_counts: dict[str, int]


def _rngs(seed: int) -> dict[str, np.random.Generator]:
    """Independent generators per component, so enabling one fault leaves the others alone."""
    names = ("motion", "scan", "render", "imu", "transport", "ghost", "sway")
    seqs = np.random.SeedSequence(seed).spawn(len(names))
    return {n: np.random.default_rng(s) for n, s in zip(names, seqs, strict=True)}


def _layers(cfg: SyntheticConfig, rngs: dict[str, np.random.Generator]) -> tuple[list[Layer], Any]:
    """Everything rays are cast against, and the scene."""
    scene = build_scene(cfg.scene, cfg.seed)
    world = list(scene.parts)
    layers = [make_layer(world, [WORLD] * len(world), lambda t, ow, dw, orr, dr: (ow, dw))]
    if cfg.faults.moving_object:
        mov = scene.moving
        if mov is None:
            raise ValueError(f"scene {cfg.scene!r} has no moving object")
        speed = cfg.faults.moving_speed_m_s
        layers.append(
            make_layer(
                [mov.part],
                [MOVING],
                lambda t, ow, dw, orr, dr: (ow - mov.centre(t, speed), dw),
            )
        )
    if cfg.operator.enabled:
        rig = rig_parts(cfg.operator.axis_mast)
        layers.append(
            make_layer(
                [p for _, p in rig], [lab for lab, _ in rig], lambda t, ow, dw, orr, dr: (orr, dr)
            )
        )
        sway = make_sway(cfg.operator, rngs["sway"])
        body = body_parts()
        layers.append(
            make_layer(
                body, [BODY] * len(body), lambda t, ow, dw, orr, dr: sway.to_body(t, orr, dr)
            )
        )
    return layers, scene


def _delays(cfg: SyntheticConfig, n: int, rng: np.random.Generator) -> Int64[np.ndarray, " N"]:
    """Transport delays (ns): exponential plus occasional stalls, or zero without the fault."""
    f = cfg.faults
    if not f.transport:
        return np.zeros(n, dtype=np.int64)
    d = rng.exponential(f.delay_mean_s, n)
    stall = rng.random(n) < f.stall_probability
    d[stall] += rng.uniform(f.stall_min_s, f.stall_max_s, int(stall.sum()))
    return np.rint(d * 1e9).astype(np.int64)


def run_synthetic(cfg: SyntheticConfig, out_dir: Path) -> SyntheticResult:
    """Generate one synthetic recording into ``out_dir`` (see module docstring)."""
    ing = load_ingest_config()
    rngs = _rngs(cfg.seed)
    f = cfg.faults
    t0 = cfg.t0_ns
    t_bl = se3_from_rt(np.eye(3), np.array(cfg.extrinsic.p_BL_m))  # eq:extrinsic
    r_rl = mount_rotation(cfg.rig.mount)
    layers, scene = _layers(cfg, rngs)
    motion = rig_motion(cfg, scene, rngs["motion"])
    spline = truth_spline(cfg, motion, t_bl)
    delta_ns = round(f.clock_offset_s * 1e9)

    # Packets, minus dropped-packet gaps; clouds of packets_per_cloud consecutive packets.
    sc = cfg.scan
    # Whole clouds only: the driver publishes a cloud once its last packet is in, so a
    # recording never ends with a partial one.
    cloud_s = sc.packets_per_cloud * sc.packet_size / sc.point_rate_hz
    n_clouds = int((cfg.duration_s - 0.01) // cloud_s)
    times = scan_times(sc, n_clouds * cloud_s, rngs["scan"])
    pk_keep = np.ones(times.packet_start_s.shape[0], dtype=bool)
    for g in f.packet_gaps_s:
        pk_keep &= ~((times.packet_start_s >= g) & (times.packet_start_s < g + f.packet_gap_s))
    ray_keep = pk_keep[times.packet]
    packet = times.packet[ray_keep]
    j = times.j[ray_keep]
    t_s = times.t_s[ray_keep]
    cloud = packet // sc.packets_per_cloud

    # Cloud stamp = start of its first packet that was sent; the time field is
    # float32 seconds after it, on the hardware scale under that fault.
    scale = f.hardware_scale if f.hardware_clock else 1.0
    first_ray = np.r_[0, np.flatnonzero(np.diff(cloud)) + 1]
    cloud_ids = cloud[first_ray]
    start_s = times.packet_start_s[packet[first_ray]]
    stamp_ns = t0 + np.rint(start_s * 1e9).astype(np.int64)  # host-time stamps
    per_ray_cloud = np.searchsorted(cloud_ids, cloud)
    time_field = ((t_s - start_s[per_ray_cloud]) / scale).astype(np.float32)
    # The time ingest assigns (eq:point-time): stamp + round(1e9 * scale * time).
    t_rec_ns = stamp_ns[per_ray_cloud] + np.rint(
        scale * time_field.astype(np.float64) * 1e9
    ).astype(np.int64)

    ghost = None
    ghost_info: dict[str, Any] | None = None  # Any: YAML
    if f.ghost:
        d_rot, d_pos = ghost_offset(rngs["ghost"], f.ghost_offset_m, f.ghost_rotation_deg)
        ghost = Ghost(f.ghost_start_s, f.ghost_duration_s, d_rot, d_pos)
        ghost_info = {
            "start_s": f.ghost_start_s,
            "duration_s": f.ghost_duration_s,
            "d_rot": d_rot.tolist(),
            "d_pos_m": d_pos.tolist(),
            "frame": "pose T_WL * dT (offset in the lidar frame)",
        }

    parts: list[Rendered] = []
    rr = rngs["render"]
    for lo in range(0, t_s.shape[0], CHUNK):
        sl = slice(lo, lo + CHUNK)
        parts.append(
            render_chunk(
                index=np.arange(lo, min(lo + CHUNK, t_s.shape[0]), dtype=np.int64),
                t_stamp_ns=t_rec_ns[sl],
                t_rel_s=t_s[sl],
                j=j[sl],
                delta_ns=delta_ns,
                t0_ns=t0,
                spline=spline,
                t_bl=t_bl,
                r_rl=r_rl,
                layers=layers,
                ghost=ghost,
                scan=sc,
                ret=cfg.returns,
                rng=rr,
            )
        )
    idx = np.concatenate([p.index for p in parts])
    xyz = np.concatenate([p.xyz for p in parts])
    intensity = np.concatenate([p.intensity for p in parts])
    label = np.concatenate([p.label for p in parts])
    is_ghost = np.concatenate([p.ghost for p in parts])
    x_world = np.concatenate([p.x_world for p in parts])
    mixed = np.concatenate([p.mixed for p in parts])
    ring = np.ones(idx.shape[0], dtype=np.uint16)  # the L2 publishes ring 1 for every return

    # Clouds as published: the non-empty ones, points in emission order.
    rc = per_ray_cloud[idx]
    counts_all = np.bincount(rc, minlength=cloud_ids.shape[0])
    published = counts_all > 0
    offsets = np.r_[0, np.cumsum(counts_all[published])].astype(np.int64)
    pub_stamp = stamp_ns[published]
    # Published when the cloud's window of packets closes (missing packets or not).
    end_ns = t0 + np.rint((cloud_ids + 1) * cloud_s * 1e9).astype(np.int64)

    imu = synthesise_imu(cfg.imu, spline, t0, cfg.duration_s, rngs["imu"])
    tr = rngs["transport"]
    imu_recv = imu.t_ns + _delays(cfg, imu.t_ns.shape[0], tr)
    cloud_recv = end_ns[published] + _delays(cfg, int(published.sum()), tr)
    h0 = t0 - round(f.hardware_behind_s * 1e9)
    if f.hardware_clock:  # sec:hw-clock: h advances 1/scale s per real s
        imu_stamp = h0 + np.rint((imu.t_ns - t0) / scale).astype(np.int64)
        cloud_stamp = h0 + np.rint((pub_stamp - t0) / scale).astype(np.int64)
    else:
        imu_stamp, cloud_stamp = imu.t_ns, pub_stamp

    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.output.bag:
        bag_dir = out_dir / "bag"
        if bag_dir.exists():
            shutil.rmtree(bag_dir)  # the generator's own output from an earlier run
        write_bag(
            bag_dir,
            BagStreams(
                imu_stamp_ns=imu_stamp,
                imu_recv_ns=imu_recv,
                gyro=imu.gyro,
                acc=imu.acc,
                cloud_stamp_ns=cloud_stamp,
                cloud_recv_ns=cloud_recv,
                offsets=offsets,
                xyz=xyz,
                intensity=intensity,
                ring=ring,
                time_s=time_field[idx],
            ),
            ing.topics.cloud,
            ing.topics.imu,
        )

    n_points = _write_ingest(
        out_dir / "ingest",
        cfg,
        ing,
        imu,
        t_rec_ns[idx],
        xyz,
        intensity,
        ring,
        label,
        cloud_stamp,
        pub_stamp,
        offsets,
        time_field[idx],
        t_bl,
        spline_info=(spline.t0_ns, delta_ns),
        truth_cols={"label": label, "ghost": is_ghost, "mixed": mixed, "x_world": x_world},
    )

    truth = out_dir / "truth"
    truth.mkdir(parents=True, exist_ok=True)
    save_trajectory(
        truth / "trajectory.npz",
        Trajectory(
            spline=spline,
            bias_t_ns=imu.bias_t_ns,
            bias_gyro=imu.bias_gyro,
            bias_acc=imu.bias_acc,
            t_bl=t_bl,
            delta_lb_ns=delta_ns,
            valid=np.ones(spline.n_knots, dtype=bool),
        ),
    )
    write_ply(truth / "scene.ply", scene.static_mesh())
    gaps = [[float(g), float(g + f.packet_gap_s)] for g in f.packet_gaps_s]
    write_yaml(
        truth / "faults.yaml",
        {
            "scene": cfg.scene,
            "mount": cfg.rig.mount,
            "height_m": cfg.rig.height_m,
            "clock_offset_ns": delta_ns,
            "hardware_clock": {"scale": scale, "h0_ns": h0} if f.hardware_clock else None,
            "transport_delays": f.transport,
            "dropped_packet_gaps_s": gaps,
            "ghost": ghost_info,
            "moving_object": None
            if not f.moving_object or scene.moving is None
            else {
                "start_m": scene.moving.start.tolist(),
                "end_m": scene.moving.end.tolist(),
                "speed_m_s": f.moving_speed_m_s,
            },
            "operator": {"axis_mast": cfg.operator.axis_mast} if cfg.operator.enabled else None,
            "fast_turns_start_s": list(motion.turns),
            "static_start_s": [0.0, cfg.motion.static_start_s],
            "labels": {str(k): v for k, v in LABEL_NAMES.items()},
        },
    )
    write_provenance(truth, "synthetic", to_dict(cfg), [])
    names, cnt = np.unique(label, return_counts=True)
    return SyntheticResult(
        out_dir=out_dir,
        n_rays=int(t_s.shape[0]),
        n_returns=int(idx.shape[0]),
        n_points=n_points,
        n_imu=int(imu.t_ns.shape[0]),
        n_clouds=int(published.sum()),
        label_counts={LABEL_NAMES[int(n)]: int(c) for n, c in zip(names, cnt, strict=True)},
    )


def _write_ingest(
    out: Path,
    cfg: SyntheticConfig,
    ing: IngestConfig,
    imu: ImuTruth,
    pt_t: Int64[np.ndarray, " N"],
    xyz: Float32[np.ndarray, "N 3"],
    intensity: Float32[np.ndarray, " N"],
    ring: np.ndarray,
    label: np.ndarray,
    cloud_stamp: Int64[np.ndarray, " C"],
    cloud_t: Int64[np.ndarray, " C"],
    offsets: Int64[np.ndarray, " C1"],
    time_field: Float32[np.ndarray, " N"],
    t_bl: np.ndarray,
    spline_info: tuple[int, int],
    truth_cols: dict[str, np.ndarray],
) -> int:
    """Write the ingest-format files of a perfect recording, and the aligned per-return truth.

    Applies ingest's range filter and stable time sort (sec:point-time), so the
    rows match what ingest stores. Returns the number of stored points.
    """
    out.mkdir(parents=True, exist_ok=True)
    pa = _libs.pyarrow()
    pq = _libs.parquet()
    r = np.linalg.norm(xyz.astype(np.float64), axis=1)
    keep = np.isfinite(r) & (r >= ing.ranges.min_m) & (r <= ing.ranges.max_m)
    sel = np.flatnonzero(keep)
    order = sel[np.argsort(pt_t[sel], kind="stable")]
    sensor_fixed = label[order] >= BODY
    pq.write_table(
        pa.table(
            {
                "t_ns": pt_t[order],
                "x": xyz[order, 0],
                "y": xyz[order, 1],
                "z": xyz[order, 2],
                "intensity": np.clip(np.rint(intensity[order]), 0, 255).astype(np.uint8),
                "ring": ring[order],
                "sensor_fixed": sensor_fixed,
            }
        ),
        out / "points.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "t_ns": imu.t_ns,
                "gyro_x": imu.gyro[:, 0],
                "gyro_y": imu.gyro[:, 1],
                "gyro_z": imu.gyro[:, 2],
                "acc_x": imu.acc[:, 0],
                "acc_y": imu.acc[:, 1],
                "acc_z": imu.acc[:, 2],
            }
        ),
        out / "imu.parquet",
    )
    oc = ing.ordering
    ords = [
        check_cloud_ordering(
            time_field[offsets[c] : offsets[c + 1]],
            max_backward_s=oc.max_backward_s,
            packet_size=oc.packet_size,
            boundary_slot_tolerance=oc.boundary_slot_tolerance,
            step_tolerance=oc.step_tolerance,
        )
        for c in range(cloud_t.shape[0])
    ]
    pq.write_table(
        pa.table(
            {
                "bag": np.zeros(cloud_t.shape[0], dtype=np.int32),
                "stamp_ns": cloud_stamp,
                "t_ns": cloud_t,
                "n_points": np.diff(offsets),
                "increment_s": np.array([o.increment_s for o in ords]),
                "n_backward": np.array([o.n_backward for o in ords], dtype=np.int64),
                "max_backward_s": np.array([o.max_backward_s for o in ords]),
                "backward_sizes_s": pa.array(
                    [list(o.backward_sizes_s) for o in ords], type=pa.list_(pa.float64())
                ),
            }
        ),
        out / "clouds.parquet",
    )
    s0, s1 = 0.0, cfg.motion.static_start_s
    write_yaml(
        out / "meta.yaml",
        {
            "source": "synthetic",
            "t0_ns": int(imu.t_ns[0]),
            "T_BL": t_bl.tolist(),
            "stamp_source": "synthetic",
            "truth_spline_t0_ns": spline_info[0],
            "clock_offset_ns": spline_info[1],
            "static_start": {
                "found": True,
                "t_start_ns": cfg.t0_ns + round(s0 * 1e9),
                "t_end_ns": cfg.t0_ns + round(s1 * 1e9),
                "gyro_bias_rad_s": imu.bias_gyro[1].tolist(),
                "acc_bias_m_s2": imu.bias_acc[1].tolist(),
            },
            "counts": {
                "points": int(order.shape[0]),
                "points_dropped_range": int(keep.shape[0] - sel.shape[0]),
                "points_sensor_fixed": int(np.count_nonzero(sensor_fixed)),
                "imu": int(imu.t_ns.shape[0]),
            },
            "health_flags": [],
        },
    )
    tc = truth_cols
    truth = out.parent / "truth"
    truth.mkdir(parents=True, exist_ok=True)
    xw = tc["x_world"][order]
    pq.write_table(
        pa.table(
            {
                "t_ns": pt_t[order],
                "label": tc["label"][order],
                "ghost": tc["ghost"][order],
                "mixed": tc["mixed"][order],
                "x_world": xw[:, 0],
                "y_world": xw[:, 1],
                "z_world": xw[:, 2],
            }
        ),
        truth / "points.parquet",
    )
    return int(order.shape[0])
