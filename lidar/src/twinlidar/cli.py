"""Command line: ``twinlidar <stage> <session_dir> [--config file.yaml]`` (Appendix A)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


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
    args = parser.parse_args(argv)

    if not args.skip_env_check:
        from twinlidar.conventions.startup import run_startup_checks

        run_startup_checks()
    if args.stage == "ingest":
        return _ingest(args)
    parser.error(f"unknown stage {args.stage}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
