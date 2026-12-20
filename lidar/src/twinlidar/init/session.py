"""Reading the ingested session for the initialiser (artefacts of Appendix A)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from twinlidar import _libs
from twinlidar.config import load_yaml
from twinlidar.init.odometry import SessionData


def load_session(session_dir: Path) -> SessionData:
    """Load ``<session_dir>/ingest/`` (points, IMU, meta) as :class:`SessionData`.

    The static interval comes from ``meta.yaml`` (sec:static-start, found by ingest).
    """
    pq = _libs.parquet()
    ing = session_dir / "ingest"
    pts = pq.read_table(ing / "points.parquet", columns=["t_ns", "x", "y", "z", "sensor_fixed"])
    imu = pq.read_table(ing / "imu.parquet")
    meta = load_yaml(ing / "meta.yaml")
    t = np.asarray(pts.column("t_ns").to_numpy(), dtype=np.int64)
    x_l = np.stack(
        [np.asarray(pts.column(c).to_numpy(), dtype=np.float32) for c in ("x", "y", "z")], axis=1
    )
    fixed = np.asarray(pts.column("sensor_fixed").to_numpy(), dtype=bool)
    it = np.asarray(imu.column("t_ns").to_numpy(), dtype=np.int64)
    gyro = np.stack(
        [np.asarray(imu.column(f"gyro_{c}").to_numpy(), dtype=np.float64) for c in "xyz"], axis=1
    )
    acc = np.stack(
        [np.asarray(imu.column(f"acc_{c}").to_numpy(), dtype=np.float64) for c in "xyz"], axis=1
    )
    ss = meta["static_start"]
    return SessionData(
        t_ns=t,
        x_l=x_l,
        usable=~fixed,
        imu_t_ns=it,
        gyro=gyro,
        acc=acc,
        t_bl=np.asarray(meta["T_BL"], dtype=np.float64),
        static_t0_ns=int(ss["t_start_ns"]),
        static_t1_ns=int(ss["t_end_ns"]),
        static_found=bool(ss["found"]),
    )
