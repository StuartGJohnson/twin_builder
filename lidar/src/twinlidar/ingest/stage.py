"""Ingest stage: bags -> session store (spec Chapter 3, implementation box "ingest").

Outputs, under ``<session>/ingest/`` (sec:artefacts):

* ``points.parquet``: t_ns (int64, host clock), x, y, z (float32, m, frame L),
  intensity (uint8), ring (uint16), sensor_fixed (bool); sorted by t_ns.
* ``imu.parquet``: t_ns (int64), gyro_x..z (rad/s), acc_x..z (m/s^2), frame B; sorted.
* ``clouds.parquet``: per cloud, stamps and ordering statistics (sec:point-time).
* ``meta.yaml``: t0, T_BL, stamp source, clock map and residuals, rates, health flags.
* ``body_mask.npz``: per-chunk sensor-fixed voxel sets (sec:body-mask).
* ``provenance.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64, UInt8, UInt16

from twinlidar import _libs
from twinlidar.config import to_dict
from twinlidar.conventions import se3_from_rt
from twinlidar.ingest.bag import RawBag, RawClouds, RawImu, read_bag
from twinlidar.ingest.body_mask import BodyMask, compute_body_mask
from twinlidar.ingest.clock import (
    ClockMap,
    EnvelopeStats,
    affine_piece,
    envelope_stats,
    fit_clock_map,
)
from twinlidar.ingest.config import IngestConfig
from twinlidar.ingest.health import StreamHealth, imu_rate_stable, stream_health
from twinlidar.ingest.imu_calib import (
    AccCalibration,
    CalibrationError,
    fit_acc_calibration,
    load_calibration,
    rest_pose_means,
)
from twinlidar.ingest.ordering import CloudOrdering, check_cloud_ordering
from twinlidar.ingest.static_start import StaticStart, detect_static_start
from twinlidar.provenance import write_provenance, write_yaml


@dataclass(frozen=True)
class IngestedBag:
    """One bag after the clock map and ordering checks, before range filtering.

    Point times are absolute host-clock ns; arrays are in bag order.
    """

    path: Path
    files: tuple[Path, ...]
    clock: ClockMap
    imu_stats: tuple[EnvelopeStats, ...]
    piecewise: tuple[bool, ...]
    cloud_scale_rel_diff: float
    cloud_stats: EnvelopeStats
    imu_unassigned: int
    clouds_unassigned: int
    imu_t_ns: Int64[np.ndarray, " M"]
    gyro: Float64[np.ndarray, "M 3"]
    acc: Float64[np.ndarray, "M 3"]
    pt_t_ns: Int64[np.ndarray, " N"]
    xyz: Float32[np.ndarray, "N 3"]
    intensity: UInt8[np.ndarray, " N"]
    ring: UInt16[np.ndarray, " N"]
    cloud_t_ns: Int64[np.ndarray, " C"]
    cloud_stamp_ns: Int64[np.ndarray, " C"]
    cloud_n: Int64[np.ndarray, " C"]
    ordering: tuple[CloudOrdering, ...]
    points_total: int  # returns in the bag's assigned clouds, before any dropping
    points_dropped_ordering: int  # returns of packets with ordering errors
    ordering_errors: tuple[str, ...]  # "cloud c: ..." for every error


@dataclass(frozen=True)
class IngestResult:
    """Summary of an ingest run (also written to meta.yaml)."""

    session_dir: Path
    n_points: int
    n_points_dropped_range: int
    n_sensor_fixed: int
    n_imu: int
    clock_scale: float
    static: StaticStart
    points: StreamHealth
    imu: StreamHealth
    flags: tuple[str, ...]


def ingest_raw_bag(raw: RawBag, cfg: IngestConfig) -> IngestedBag:
    """Map one bag's times to the host clock and check point ordering.

    Packets with ordering errors (sec:point-time, Ordering) are dropped and counted.
    """
    ck = cfg.clock
    if ck.fit_messages != "imu":
        raise ValueError("clock.fit_messages must be 'imu' (sec:hw-clock)")
    imu = raw.imu
    clouds = raw.clouds
    cmap, stats, piecewise = fit_clock_map(
        imu.stamp_ns,
        imu.recv_ns,
        reset_jump_ns=round(ck.reset_jump_s * 1e9),
        reorder_max_ns=round(ck.reorder_max_s * 1e9),
        window_ns=round(ck.window_s * 1e9),
        probe_ns=round(ck.envelope_probe_s * 1e9),
        drift_max_s=ck.envelope_drift_max_s,
        min_delay_ns=round(ck.assign_min_delay_s * 1e9),
        max_delay_ns=round(ck.assign_max_delay_s * 1e9),
        agree_ns=round(ck.assign_agree_s * 1e9),
        span_margin_ns=round(ck.assign_span_margin_s * 1e9),
        min_piece_hw_ns=round(ck.piece_min_hw_s * 1e9),
        line_tol_ns=round(ck.piece_line_tol_s * 1e9),
    )
    # Messages that fit no clock piece (or more than one) cannot be timed: drop and count.
    imu_keep = cmap.assign(imu.stamp_ns, imu.recv_ns) >= 0
    cloud_keep = cmap.assign(clouds.stamp_ns, clouds.recv_ns) >= 0
    imu = _keep_imu(imu, imu_keep)
    clouds = _keep_clouds(clouds, cloud_keep)
    imu_t = cmap.apply(imu.stamp_ns, imu.recv_ns)

    # Cloud stream fitted separately: its scale must agree with the IMU's (sec:hw-clock, Checks).
    rel = _cloud_scale_rel_diff(cmap, clouds.stamp_ns, clouds.recv_ns)
    cloud_t = cmap.apply(clouds.stamp_ns, clouds.recv_ns)
    cstats = envelope_stats(clouds.recv_ns, cloud_t, round(ck.envelope_probe_s * 1e9))

    # Ordering per cloud, on the hardware scale (sec:point-time, Ordering).
    oc = cfg.ordering
    offs = clouds.offsets
    ordering: list[CloudOrdering] = []
    errors: list[str] = []
    for c in range(clouds.stamp_ns.shape[0]):
        o = check_cloud_ordering(
            clouds.time_s[offs[c] : offs[c + 1]],
            max_backward_s=oc.max_backward_s,
            packet_size=oc.packet_size,
            boundary_slot_tolerance=oc.boundary_slot_tolerance,
            step_tolerance=oc.step_tolerance,
        )
        ordering.append(o)
        errors.extend(f"cloud {c}: {e}" for e in o.errors)
    # Returns of packets with ordering errors are dropped and counted (sec:point-time).
    pt_keep = (
        np.concatenate([o.keep for o in ordering])
        if ordering
        else np.zeros(clouds.time_s.shape[0], dtype=bool)
    )

    # eq:point-time with the clock map: t_i = map(h_c) + round(1e9 * a * dt_i).
    counts = np.diff(offs)
    slopes = cmap.slopes(clouds.stamp_ns, clouds.recv_ns)
    per_t = np.repeat(cloud_t, counts)
    per_a = np.repeat(slopes, counts)
    pt_t = per_t + np.rint(per_a * clouds.time_s.astype(np.float64) * 1e9).astype(np.int64)
    intensity = np.clip(np.rint(clouds.intensity), 0, 255).astype(np.uint8)
    kept_per_cloud = (
        np.add.reduceat(pt_keep.astype(np.int64), offs[:-1]) if counts.shape[0] else counts
    )
    kept_per_cloud = np.where(counts > 0, kept_per_cloud, 0)
    return IngestedBag(
        path=raw.path,
        files=raw.files,
        clock=cmap,
        imu_stats=tuple(stats),
        piecewise=tuple(piecewise),
        cloud_scale_rel_diff=rel,
        cloud_stats=cstats,
        imu_unassigned=int(np.count_nonzero(~imu_keep)),
        clouds_unassigned=int(np.count_nonzero(~cloud_keep)),
        imu_t_ns=imu_t,
        gyro=imu.gyro,
        acc=imu.acc,
        pt_t_ns=pt_t[pt_keep],
        xyz=clouds.xyz[pt_keep],
        intensity=intensity[pt_keep],
        ring=clouds.ring[pt_keep],
        cloud_t_ns=cloud_t,
        cloud_stamp_ns=clouds.stamp_ns,
        cloud_n=kept_per_cloud.astype(np.int64),
        ordering=tuple(ordering),
        points_total=int(pt_keep.shape[0]),
        points_dropped_ordering=int(np.count_nonzero(~pt_keep)),
        ordering_errors=tuple(errors),
    )


def _cloud_scale_rel_diff(
    cmap: ClockMap, h: Int64[np.ndarray, " C"], r: Int64[np.ndarray, " C"]
) -> float:
    """Largest relative disagreement of cloud and IMU scales, one cloud fit per clock piece.

    One fit across a clock reset would mix two epochs and report a meaningless
    scale. Pieces with fewer than two clouds, or with equal stamps, have no
    cloud scale and are skipped; 0 when no piece has one.
    """
    idx = cmap.assign(h, r)
    worst = 0.0
    for i in range(len(cmap.pieces)):
        sel = idx == i
        hs, rs = h[sel], r[sel]
        if hs.shape[0] < 2 or int(hs.min()) == int(hs.max()):
            continue
        a_cloud = float(affine_piece(hs, rs).slopes(hs[:1])[0])
        a_imu = float(np.median(cmap.pieces[i].slopes(hs)))
        worst = max(worst, abs(a_cloud - a_imu) / a_imu)
    return worst


def _keep_imu(imu: RawImu, keep: Bool[np.ndarray, " M"]) -> RawImu:
    """The IMU messages selected by ``keep``."""
    return replace(
        imu,
        stamp_ns=imu.stamp_ns[keep],
        recv_ns=imu.recv_ns[keep],
        gyro=imu.gyro[keep],
        acc=imu.acc[keep],
    )


def _keep_clouds(clouds: RawClouds, keep: Bool[np.ndarray, " C"]) -> RawClouds:
    """The clouds selected by ``keep``, with their points and rebuilt offsets."""
    counts = np.diff(clouds.offsets)
    pts = np.repeat(keep, counts)
    return replace(
        clouds,
        stamp_ns=clouds.stamp_ns[keep],
        recv_ns=clouds.recv_ns[keep],
        offsets=np.r_[0, np.cumsum(counts[keep])].astype(np.int64),
        xyz=clouds.xyz[pts],
        intensity=clouds.intensity[pts],
        ring=clouds.ring[pts],
        time_s=clouds.time_s[pts],
    )


def _range_keep(xyz: Float32[np.ndarray, "N 3"], cfg: IngestConfig) -> Bool[np.ndarray, " N"]:
    r = np.linalg.norm(xyz.astype(np.float64), axis=1)
    return np.isfinite(r) & (r >= cfg.ranges.min_m) & (r <= cfg.ranges.max_m)


def _stats_dict(s: EnvelopeStats) -> dict[str, float | int]:
    return {
        "count": s.count,
        "median_s": s.median_s,
        "p95_s": s.p95_s,
        "max_s": s.max_s,
        "min_s": s.min_s,
        "envelope_drift_s": s.drift_s,
    }


def _health_dict(h: StreamHealth) -> dict[str, float | bool]:
    return {
        "rate_hz": h.rate_hz,
        "min_second_rate_hz": h.min_second_rate_hz,
        "max_second_rate_hz": h.max_second_rate_hz,
        "max_gap_s": h.max_gap_s,
        "start_late_s": h.start_late_s,
        "end_early_s": h.end_early_s,
        "rate_ok": h.rate_ok,
        "gap_ok": h.gap_ok,
    }


def run_ingest(session_dir: Path, bag_dirs: list[Path], cfg: IngestConfig) -> IngestResult:
    """Run the ingest stage and write ``<session_dir>/ingest/``.

    Args:
        session_dir: session directory (created if missing).
        bag_dirs: one or more rosbag2 directories, in recording order.
        cfg: ingest configuration.

    Returns:
        A summary of the run.
    """
    if not bag_dirs:
        raise ValueError("ingest needs at least one bag directory")
    bags = [ingest_raw_bag(read_bag(p, cfg.topics.cloud, cfg.topics.imu), cfg) for p in bag_dirs]

    imu_t = np.concatenate([b.imu_t_ns for b in bags])
    gyro = np.concatenate([b.gyro for b in bags])
    acc = np.concatenate([b.acc for b in bags])
    order = np.argsort(imu_t, kind="stable")
    imu_t, gyro, acc = imu_t[order], gyro[order], acc[order]

    pt_t = np.concatenate([b.pt_t_ns for b in bags])
    xyz = np.concatenate([b.xyz for b in bags])
    intensity = np.concatenate([b.intensity for b in bags])
    ring = np.concatenate([b.ring for b in bags])
    # Recording health is judged on every mapped return, before range filtering:
    # returns outside the range limits were still delivered (sec:health).
    pt_t_all = np.sort(pt_t, kind="stable")
    keep = _range_keep(xyz, cfg)
    dropped = int(keep.shape[0] - np.count_nonzero(keep))
    pt_t, xyz, intensity, ring = pt_t[keep], xyz[keep], intensity[keep], ring[keep]
    order = np.argsort(pt_t, kind="stable")  # sec:point-time: stable sort before storage
    pt_t, xyz, intensity, ring = pt_t[order], xyz[order], intensity[order], ring[order]

    # sec:imu-calib: ingest writes calibrated accelerometer readings.
    cal = _load_acc_calibration(cfg)
    if cal is not None:
        acc = cal.apply(acc)

    ss = cfg.static_start
    static = detect_static_start(
        imu_t,
        gyro,
        acc,
        window_s=ss.window_s,
        n_subwindows=ss.n_subwindows,
        eps_gyro_rad_s=ss.eps_gyro_rad_s,
        eps_acc_m_s2=ss.eps_acc_m_s2,
        max_norm_fraction=ss.max_norm_fraction,
        max_gap_s=ss.max_gap_s,
        fallback_duration_s=ss.fallback_duration_s,
        gravity_m_s2=ss.gravity_m_s2,
    )

    t_bl = se3_from_rt(np.eye(3), np.array(cfg.extrinsic.p_BL_m))  # eq:extrinsic
    if cfg.body_mask.enabled:
        mask = compute_body_mask(
            pt_t, xyz, imu_t, gyro, static.gyro_bias, t_bl[:3, :3], cfg.body_mask
        )
    else:
        mask = None
    sensor_fixed = mask.point_flag if mask is not None else np.zeros(pt_t.shape[0], dtype=bool)

    hc = cfg.health
    # Both streams are judged over the shared session interval, so one that
    # starts late or stops early is caught (sec:health).
    ends = [(int(t[0]), int(t[-1])) for t in (pt_t_all, imu_t) if t.shape[0]]
    session_ns = (min(e[0] for e in ends), max(e[1] for e in ends)) if ends else None
    pts_h = stream_health(pt_t_all, hc.nominal_point_rate_hz, hc, session_ns)
    imu_h = stream_health(imu_t, hc.nominal_imu_rate_hz, hc, session_ns)
    imu_stable = imu_rate_stable(imu_t, hc.imu_rate_stability)
    ordering = [o for b in bags for o in b.ordering]
    n_back = np.array([o.n_backward for o in ordering], dtype=np.int64)
    max_back = np.array([o.max_backward_s for o in ordering], dtype=np.float64)
    max_rel = max(b.cloud_scale_rel_diff for b in bags)
    scales = [float(p.slopes(p.knots_hw_ns[:1])[0]) for b in bags for p in b.clock.pieces]
    static_norm = float(np.linalg.norm(static.mean_acc))

    flags: list[str] = []
    if not pts_h.rate_ok:
        flags.append("point_rate_low")
    if not pts_h.gap_ok:
        flags.append("point_gap")
    if not imu_h.rate_ok:
        flags.append("imu_rate_low")
    if not imu_h.gap_ok:
        flags.append("imu_gap")
    if not imu_stable:
        flags.append("imu_rate_unstable")
    if max_rel > cfg.clock.scale_agreement:
        flags.append("cloud_imu_scale_disagree")
    if any(pw for b in bags for pw in b.piecewise):
        flags.append("clock_piecewise")
    if sum(len(b.clock.pieces) for b in bags) > len(bags):
        flags.append("clock_reset")
    # sec:hw-clock: flag when more than unassigned_max_fraction of either stream is dropped.
    imu_drop = sum(b.imu_unassigned for b in bags)
    cloud_drop = sum(b.clouds_unassigned for b in bags)
    imu_total = imu_drop + sum(b.imu_t_ns.shape[0] for b in bags)
    cloud_total = cloud_drop + sum(b.cloud_t_ns.shape[0] for b in bags)
    max_frac = cfg.clock.unassigned_max_fraction
    if imu_drop > max_frac * imu_total or cloud_drop > max_frac * cloud_total:
        flags.append("clock_unassigned_messages")
    # sec:point-time: flag when more than drop_max_fraction of returns fall in
    # packets dropped for ordering errors.
    ord_drop = sum(b.points_dropped_ordering for b in bags)
    ord_total = sum(b.points_total for b in bags)
    if ord_drop > cfg.ordering.drop_max_fraction * ord_total:
        flags.append("ordering_drops")
    if not static.found:
        flags.append("no_static_start")
    if cal is None:
        flags.append("no_acc_calibration")

    out = session_dir / "ingest"
    out.mkdir(parents=True, exist_ok=True)
    pa = _libs.pyarrow()
    pq = _libs.parquet()
    pq.write_table(
        pa.table(
            {
                "t_ns": pt_t,
                "x": xyz[:, 0],
                "y": xyz[:, 1],
                "z": xyz[:, 2],
                "intensity": intensity,
                "ring": ring,
                "sensor_fixed": sensor_fixed,
            }
        ),
        out / "points.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "t_ns": imu_t,
                "gyro_x": gyro[:, 0],
                "gyro_y": gyro[:, 1],
                "gyro_z": gyro[:, 2],
                "acc_x": acc[:, 0],
                "acc_y": acc[:, 1],
                "acc_z": acc[:, 2],
            }
        ),
        out / "imu.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "bag": np.concatenate(
                    [np.full(b.cloud_t_ns.shape[0], i, dtype=np.int32) for i, b in enumerate(bags)]
                ),
                "stamp_ns": np.concatenate([b.cloud_stamp_ns for b in bags]),
                "t_ns": np.concatenate([b.cloud_t_ns for b in bags]),
                "n_points": np.concatenate([b.cloud_n for b in bags]),
                "increment_s": np.array([o.increment_s for o in ordering]),
                "n_backward": n_back,
                "max_backward_s": max_back,
                "backward_sizes_s": pa.array(
                    [list(o.backward_sizes_s) for o in ordering], type=pa.list_(pa.float64())
                ),
            }
        ),
        out / "clouds.parquet",
    )
    if mask is not None:
        _write_mask(out / "body_mask.npz", mask)
    else:
        # No mask this run: a mask left by an earlier run would not match points.parquet.
        (out / "body_mask.npz").unlink(missing_ok=True)

    meta: dict[str, Any] = {  # Any: YAML document
        "t0_ns": int(imu_t[0]),
        "T_BL": t_bl.tolist(),
        "stamp_source": "hardware" if abs(float(np.median(scales)) - 1.0) > 0.05 else "system",
        "clock": [
            {
                "bag": str(b.path.resolve()),
                "pieces": [
                    {
                        "recv_start_ns": p.recv_start_ns,
                        "recv_end_ns": p.recv_end_ns,
                        "knots_hw_ns": p.knots_hw_ns.tolist(),
                        "knots_host_ns": p.knots_host_ns.tolist(),
                        "scale": float(p.slopes(p.knots_hw_ns[:1])[0]),
                        "piecewise": pw,
                        "imu_residuals": _stats_dict(st),
                    }
                    for p, st, pw in zip(b.clock.pieces, b.imu_stats, b.piecewise, strict=True)
                ],
                "cloud_scale_rel_diff": b.cloud_scale_rel_diff,
                "cloud_residuals": _stats_dict(b.cloud_stats),
            }
            for b in bags
        ],
        "rates": {
            "points": _health_dict(pts_h),
            "imu": _health_dict(imu_h),
            "imu_rate_stable": imu_stable,
        },
        "ordering": {
            "clouds": len(ordering),
            "clouds_with_backward_steps": int(np.count_nonzero(n_back)),
            "backward_steps": int(n_back.sum()),
            "max_backward_s": float(max_back.max()) if max_back.shape[0] else 0.0,
            "errors": sum(len(b.ordering_errors) for b in bags),
            "first_errors": [f"{b.path.name}: {e}" for b in bags for e in b.ordering_errors][:20],
        },
        "static_start": {
            "found": static.found,
            "t_start_ns": static.t_start_ns,
            "t_end_ns": static.t_end_ns,
            "gyro_bias_rad_s": static.gyro_bias.tolist(),
            "acc_bias_m_s2": static.acc_bias.tolist(),
            "mean_acc_m_s2": static.mean_acc.tolist(),
            "acc_norm_m_s2": static_norm,
            "acc_unit_inferred": "m/s^2"
            if abs(static_norm - cfg.static_start.gravity_m_s2) < abs(static_norm - 1.0)
            else "g",
        },
        "acc_calibration": None
        if cal is None
        else {
            "file": str(Path(cfg.imu_calibration.file).expanduser().resolve()),
            "serial": cal.serial,
            "acc_scale": cal.scale.tolist(),
            "acc_bias_m_s2": cal.bias.tolist(),
            "residual_rms_m_s2": cal.residual_rms_m_s2,
            "n_poses": cal.n_poses,
        },
        "clock_unassigned": {
            "imu": imu_drop,
            "clouds": cloud_drop,
        },
        "counts": {
            "points": int(pt_t.shape[0]),
            "points_dropped_range": dropped,
            "points_dropped_ordering": ord_drop,
            "points_sensor_fixed": int(np.count_nonzero(sensor_fixed)),
            "imu": int(imu_t.shape[0]),
        },
        "health_flags": flags,
        "unavailable": ["packet_loss_counters", "dirty_cover_percent"],
    }
    write_yaml(out / "meta.yaml", meta)
    inputs = [f for b in bags for f in b.files]
    if cal is not None:
        # The calibration changes every stored acceleration: hash it like a bag file.
        inputs.append(Path(cfg.imu_calibration.file).expanduser())
    write_provenance(out, "ingest", to_dict(cfg), inputs)
    return IngestResult(
        session_dir=session_dir,
        n_points=int(pt_t.shape[0]),
        n_points_dropped_range=dropped,
        n_sensor_fixed=int(np.count_nonzero(sensor_fixed)),
        n_imu=int(imu_t.shape[0]),
        clock_scale=float(np.median(scales)),
        static=static,
        points=pts_h,
        imu=imu_h,
        flags=tuple(flags),
    )


def run_imu_calibration(bag_dir: Path, cfg: IngestConfig, serial: str) -> AccCalibration:
    """Fit the accelerometer calibration of sec:imu-calib from a calibration recording.

    Rest poses are the intervals passing eq:static-test for at least
    ``imu_calibration.min_pose_s``; IMU times are mapped with the clock map first so
    the window length is in real seconds.

    Raises:
        CalibrationError: too few poses, a rank-deficient pose set, or a residual
            above ``imu_calibration.max_residual_rms_m_s2``.
    """
    raw = read_bag(bag_dir, cfg.topics.cloud, cfg.topics.imu)
    ck = cfg.clock
    cmap, _, _ = fit_clock_map(
        raw.imu.stamp_ns,
        raw.imu.recv_ns,
        reset_jump_ns=round(ck.reset_jump_s * 1e9),
        reorder_max_ns=round(ck.reorder_max_s * 1e9),
        window_ns=round(ck.window_s * 1e9),
        probe_ns=round(ck.envelope_probe_s * 1e9),
        drift_max_s=ck.envelope_drift_max_s,
        min_delay_ns=round(ck.assign_min_delay_s * 1e9),
        max_delay_ns=round(ck.assign_max_delay_s * 1e9),
        agree_ns=round(ck.assign_agree_s * 1e9),
        span_margin_ns=round(ck.assign_span_margin_s * 1e9),
        min_piece_hw_ns=round(ck.piece_min_hw_s * 1e9),
        line_tol_ns=round(ck.piece_line_tol_s * 1e9),
    )
    imu = _keep_imu(raw.imu, cmap.assign(raw.imu.stamp_ns, raw.imu.recv_ns) >= 0)
    t = cmap.apply(imu.stamp_ns, imu.recv_ns)
    order = np.argsort(t, kind="stable")
    ss = cfg.static_start
    ic = cfg.imu_calibration
    means = rest_pose_means(
        t[order],
        imu.gyro[order],
        imu.acc[order],
        window_s=ss.window_s,
        n_subwindows=ss.n_subwindows,
        eps_gyro_rad_s=ss.eps_gyro_rad_s,
        eps_acc_m_s2=ss.eps_acc_m_s2,
        max_norm_fraction=ic.pose_norm_fraction,  # sec:imu-calib: widened to 20%
        max_gap_s=ss.max_gap_s,
        gravity_m_s2=ss.gravity_m_s2,
        min_pose_s=ic.min_pose_s,
    )
    if means.shape[0] < ic.min_poses:
        raise CalibrationError(
            f"{bag_dir}: found {means.shape[0]} rest poses of >= {ic.min_pose_s} s, "
            f"need {ic.min_poses}"
        )
    cal = fit_acc_calibration(means, ss.gravity_m_s2, serial=serial)
    if cal.residual_rms_m_s2 > ic.max_residual_rms_m_s2:
        raise CalibrationError(
            f"calibration residual {cal.residual_rms_m_s2:.4f} m/s^2 exceeds "
            f"{ic.max_residual_rms_m_s2} m/s^2: a full (non-diagonal) S_a is needed"
        )
    return cal


def _load_acc_calibration(cfg: IngestConfig) -> AccCalibration | None:
    """The unit's accelerometer calibration, or None (sec:imu-calib: then S_a = I)."""
    if not cfg.imu_calibration.file:
        return None
    cal = load_calibration(Path(cfg.imu_calibration.file).expanduser())
    if cal.residual_rms_m_s2 > cfg.imu_calibration.max_residual_rms_m_s2:
        raise CalibrationError(
            f"calibration residual {cal.residual_rms_m_s2:.4f} m/s^2 exceeds "
            f"{cfg.imu_calibration.max_residual_rms_m_s2} m/s^2: a full S_a is needed"
        )
    return cal


def _write_mask(path: Path, mask: BodyMask) -> None:
    np.savez_compressed(
        path,
        chunk_t0_ns=mask.chunk_t0_ns,
        chunk_t1_ns=mask.chunk_t1_ns,
        chunk_inherited=mask.chunk_inherited,
        chunk_offsets=mask.chunk_offsets,
        voxels=mask.voxels,
        voxel_m=np.float64(mask.grid.voxel_m),
        radius_m=np.float64(mask.grid.radius_m),
        grid_half=np.int64(mask.grid.half),
    )
