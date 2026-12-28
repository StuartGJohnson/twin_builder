"""Command line: ``twinlidar <stage> <session_dir> [--config file.yaml]`` (Appendix A)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _ingest(args: argparse.Namespace) -> int:
    from twinlidar.ingest import load_ingest_config, run_ingest

    cfg = load_ingest_config(args.config)
    bags: list[Path] = list(args.bag)
    res = run_ingest(args.session_dir, bags, cfg)
    print(f"ingest -> {res.session_dir / 'ingest'}")
    print(
        f"  points {res.n_points} (dropped by range {res.n_points_dropped_range}, "
        f"sensor-fixed {res.n_sensor_fixed}), imu {res.n_imu}"
    )
    print(f"  clock scale {res.clock_scale:.6f}")
    print(
        f"  rates: points {res.points.rate_hz:.0f} Hz"
        f" (max gap {res.points.max_gap_s * 1e3:.1f} ms),"
        f" imu {res.imu.rate_hz:.1f} Hz (max gap {res.imu.max_gap_s * 1e3:.1f} ms)"
    )
    if not res.static.found:
        print(
            "  warning: no static start found; first second treated as quasi-static",
            file=sys.stderr,
        )
    print(f"  health flags: {', '.join(res.flags) if res.flags else 'none'}")
    return 0


def _imu_calib(args: argparse.Namespace) -> int:
    from twinlidar.ingest import load_ingest_config
    from twinlidar.ingest.imu_calib import save_calibration
    from twinlidar.ingest.stage import run_imu_calibration

    cfg = load_ingest_config(args.config)
    cal = run_imu_calibration(args.bag, cfg, args.serial)
    save_calibration(args.out, cal)
    print(f"imu-calib -> {args.out}")
    print(f"  poses {cal.n_poses}, residual RMS {cal.residual_rms_m_s2:.4f} m/s^2")
    print(f"  scale {np.round(cal.scale, 5).tolist()}, bias {np.round(cal.bias, 4).tolist()} m/s^2")
    return 0


def _synthetic(args: argparse.Namespace) -> int:
    import dataclasses

    from twinlidar.synthetic import load_synthetic_config, run_synthetic

    cfg = load_synthetic_config(args.config)
    if args.scene is not None:
        cfg = dataclasses.replace(cfg, scene=args.scene)
    if args.seed is not None:
        cfg = dataclasses.replace(cfg, seed=args.seed)
    res = run_synthetic(cfg, args.out_dir)
    print(f"synthetic -> {res.out_dir}")
    print(f"  scene {cfg.scene}, mount {cfg.rig.mount}, {cfg.duration_s:.0f} s, seed {cfg.seed}")
    print(
        f"  rays {res.n_rays}, returns {res.n_returns}, stored points {res.n_points}, "
        f"clouds {res.n_clouds}, imu {res.n_imu}"
    )
    print("  returns by label: " + ", ".join(f"{k} {v}" for k, v in res.label_counts.items()))
    if args.preview is not None:
        from twinlidar.synthetic.preview import write_previews

        for p in write_previews(args.out_dir, args.preview, cfg.scene, cfg.motion.static_start_s):
            print(f"  preview {p}")
    return 0


def _init(args: argparse.Namespace) -> int:
    from twinlidar.ingest import load_ingest_config
    from twinlidar.init.config import load_init_config
    from twinlidar.init.stage import run_init_stage
    from twinlidar.trajectory import load_trajectory_config

    cfg = load_init_config(args.config)
    tcfg = load_trajectory_config(args.trajectory_config)
    res = run_init_stage(args.session_dir, cfg, tcfg, load_ingest_config(args.ingest_config))
    n = len(res.records)
    print(f"init -> {args.session_dir / 'init'}")
    print(f"  windows {n}, suspect {int(res.suspect.sum())}")
    if res.pass2 is not None:
        p2 = res.pass2
        print(
            f"  second pass: tested {p2.n_tested}, testable {p2.n_testable}, "
            f"contradicted {p2.n_contradicted}, voxels added {p2.added.shape[0]}, "
            f"re-runs {res.reruns}"
        )
    return 0


def _consistency(args: argparse.Namespace) -> int:
    from twinlidar.consistency.config import load_consistency_config
    from twinlidar.consistency.stage import run_consistency_stage
    from twinlidar.trajectory import load_trajectory_config

    cfg = load_consistency_config(args.config)
    tcfg = load_trajectory_config(args.trajectory_config)
    res = run_consistency_stage(args.session_dir, cfg, tcfg)
    n_odo = res.cuts.n - 1
    loops = res.weights[n_odo:]
    print(f"consistency -> {args.session_dir / 'consistency'}")
    print(
        f"  segments {res.cuts.n} (suspect cuts {int(res.cuts.suspect_cut.sum())}), "
        f"candidate pairs {len(res.pairs)}, hypotheses {len(res.hypotheses)}"
    )
    print(
        f"  loop edges accepted {int(np.count_nonzero(loops > 0.5))}, "
        f"rejected by free space {int(np.count_nonzero(res.fs_rejected[n_odo:]))}; "
        f"re-registered {int(np.count_nonzero(res.status == 1))}, "
        f"excluded {int(np.count_nonzero(res.status == 2))}"
    )
    return 0


def _plane_refinement(args: argparse.Namespace) -> int:
    from twinlidar.plane_refinement.config import load_plane_refinement_config
    from twinlidar.plane_refinement.refine import LABELS, RoundRecord
    from twinlidar.plane_refinement.stage import default_noise, run_plane_refinement_stage
    from twinlidar.trajectory import load_trajectory_config

    def report(r: RoundRecord) -> None:
        print(
            f"  s0 {r.root_m:g} m round {r.round}: planes {r.leaves}, pooled RMS "
            f"{r.pooled_rms:.4f}, largest update {r.update_m * 1e3:.2f} mm {r.update_deg:.4f} deg",
            flush=True,
        )

    cfg = load_plane_refinement_config(args.config)
    inp, res = run_plane_refinement_stage(
        args.session_dir, cfg, load_trajectory_config(args.trajectory_config), report
    )
    print(f"plane-refinement -> {args.session_dir / 'plane_refinement'}")
    pm = res.pmap
    print(
        f"  planes {pm.n_leaves}, median thickness {np.median(pm.rms) * 1e3:.2f} mm, "
        f"pooled RMS {pm.pooled_rms:.4f} of the noise"
    )
    counts = np.bincount(res.label, minlength=len(LABELS)).tolist()
    print("  returns: " + ", ".join(f"{k} {n}" for k, n in zip(LABELS, counts, strict=True)))
    if not all(res.converged):
        print("  warning: stopped at the round limit before converging", file=sys.stderr)
    for j in np.flatnonzero(res.misplaced).tolist():
        print(
            f"  warning: segment {j} is misplaced: re-run consistency with it untrusted",
            file=sys.stderr,
        )
    if args.plots is not None:
        from twinlidar.plane_refinement.plots import write_plots

        truth = args.session_dir / "truth" / "trajectory.npz"
        for p in write_plots(
            args.plots, inp, res, cfg, default_noise(), truth if truth.is_file() else None
        ):
            print(f"  plot {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``twinlidar`` command."""
    parser = argparse.ArgumentParser(prog="twinlidar")
    parser.add_argument(
        "--skip-env-check", action="store_true", help="skip the start-up environment assertions"
    )
    sub = parser.add_subparsers(dest="stage", required=True)
    p_ing = sub.add_parser("ingest", help="bags -> session store (spec Chapter 3)")
    p_ing.add_argument("session_dir", type=Path)
    p_ing.add_argument(
        "--bag",
        type=Path,
        action="append",
        required=True,
        help="rosbag2 directory; repeat for several, in recording order",
    )
    p_ing.add_argument("--config", type=Path, default=None)
    p_cal = sub.add_parser(
        "imu-calib", help="accelerometer calibration from a rest-pose recording (sec:imu-calib)"
    )
    p_cal.add_argument("--bag", type=Path, required=True, help="calibration rosbag2 directory")
    p_cal.add_argument("--out", type=Path, required=True, help="calibration YAML to write")
    p_cal.add_argument("--serial", required=True, help="serial number of the IMU unit")
    p_cal.add_argument("--config", type=Path, default=None)
    p_syn = sub.add_parser(
        "synthetic", help="synthetic recording with ground truth (spec Chapter 12)"
    )
    p_syn.add_argument("out_dir", type=Path)
    p_syn.add_argument("--config", type=Path, default=None)
    p_syn.add_argument("--scene", choices=["room", "corridor", "clutter", "outdoor"], default=None)
    p_syn.add_argument("--seed", type=int, default=None)
    p_syn.add_argument(
        "--preview", type=Path, default=None, help="directory for preview PNGs (optional)"
    )
    p_init = sub.add_parser("init", help="initial trajectory (spec Chapter 5)")
    p_init.add_argument("session_dir", type=Path)
    p_init.add_argument("--config", type=Path, default=None, help="init config override")
    p_init.add_argument("--trajectory-config", type=Path, default=None)
    p_init.add_argument(
        "--ingest-config",
        type=Path,
        default=None,
        help="for the body-mask grid if ingest wrote none",
    )
    p_con = sub.add_parser("consistency", help="global consistency (spec Chapter 6)")
    p_con.add_argument("session_dir", type=Path)
    p_con.add_argument("--config", type=Path, default=None, help="consistency config override")
    p_con.add_argument("--trajectory-config", type=Path, default=None)
    p_ref = sub.add_parser("plane-refinement", help="plane bundle adjustment (spec Chapter 7)")
    p_ref.add_argument("session_dir", type=Path)
    p_ref.add_argument("--config", type=Path, default=None, help="plane refinement config override")
    p_ref.add_argument("--trajectory-config", type=Path, default=None)
    p_ref.add_argument("--plots", type=Path, default=None, help="directory for figures (optional)")
    args = parser.parse_args(argv)

    if not args.skip_env_check:
        from twinlidar.conventions.startup import run_startup_checks

        run_startup_checks()
    if args.stage == "ingest":
        return _ingest(args)
    if args.stage == "imu-calib":
        return _imu_calib(args)
    if args.stage == "synthetic":
        return _synthetic(args)
    if args.stage == "init":
        return _init(args)
    if args.stage == "consistency":
        return _consistency(args)
    if args.stage == "plane-refinement":
        return _plane_refinement(args)
    parser.error(f"unknown stage {args.stage}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
