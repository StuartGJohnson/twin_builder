"""Write a synthetic recording as an MCAP rosbag2 in the L2 driver's layout (sec:synthetic).

Message layout as published by the Unitree ROS 2 driver (sec:recorded): IMU on
``sensor_msgs/Imu`` (frame ``unilidar_imu``, orientation unused), clouds on
``sensor_msgs/PointCloud2`` (frame ``unilidar_lidar``) with fields x, y, z,
intensity (float32), ring (uint16) and time (float32, s, relative to the header
stamp). Header stamps and log (receive) times are given in ns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Float32, Float64, Int64, UInt16


@dataclass(frozen=True)
class BagStreams:
    """What goes into the bag.

    Attributes:
        imu_stamp_ns: IMU header stamps (ns), shape (M,).
        imu_recv_ns: IMU log times (ns, host clock), shape (M,).
        gyro: rad/s, frame B, shape (M, 3).
        acc: m/s^2, frame B, shape (M, 3).
        cloud_stamp_ns: cloud header stamps (ns), shape (C,).
        cloud_recv_ns: cloud log times (ns, host clock), shape (C,).
        offsets: start of each cloud's points, shape (C + 1,).
        xyz: points in L (m), shape (P, 3).
        intensity: float32 0..255, shape (P,).
        ring: uint16, shape (P,).
        time_s: per-point time field (s, relative to the cloud stamp), shape (P,).
    """

    imu_stamp_ns: Int64[np.ndarray, " M"]
    imu_recv_ns: Int64[np.ndarray, " M"]
    gyro: Float64[np.ndarray, "M 3"]
    acc: Float64[np.ndarray, "M 3"]
    cloud_stamp_ns: Int64[np.ndarray, " C"]
    cloud_recv_ns: Int64[np.ndarray, " C"]
    offsets: Int64[np.ndarray, " C1"]
    xyz: Float32[np.ndarray, "P 3"]
    intensity: Float32[np.ndarray, " P"]
    ring: UInt16[np.ndarray, " P"]
    time_s: Float32[np.ndarray, " P"]


def write_bag(path: Path, s: BagStreams, cloud_topic: str, imu_topic: str) -> None:
    """Write ``s`` as a new MCAP rosbag2 directory at ``path`` (must not exist)."""
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    t = ts.types
    header_t = t["std_msgs/msg/Header"]
    time_t = t["builtin_interfaces/msg/Time"]
    vec_t = t["geometry_msgs/msg/Vector3"]
    quat_t = t["geometry_msgs/msg/Quaternion"]
    imu_t = t["sensor_msgs/msg/Imu"]
    field_t = t["sensor_msgs/msg/PointField"]
    cloud_t = t["sensor_msgs/msg/PointCloud2"]

    def header(ns: int, frame: str) -> Any:  # Any: rosbags message classes are generated
        return header_t(
            stamp=time_t(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000), frame_id=frame
        )

    fields: list[Any] = [  # Any: rosbags message classes are generated
        field_t(name="x", offset=0, datatype=7, count=1),
        field_t(name="y", offset=4, datatype=7, count=1),
        field_t(name="z", offset=8, datatype=7, count=1),
        field_t(name="intensity", offset=16, datatype=7, count=1),
        field_t(name="ring", offset=20, datatype=4, count=1),
        field_t(name="time", offset=24, datatype=7, count=1),
    ]
    dtype = np.dtype(
        {
            "names": ["x", "y", "z", "intensity", "ring", "time"],
            "formats": ["<f4", "<f4", "<f4", "<f4", "<u2", "<f4"],
            "offsets": [0, 4, 8, 16, 20, 24],
            "itemsize": 32,
        }
    )
    zeros9 = np.zeros(9, dtype=np.float64)
    events: list[tuple[int, int, bytes]] = []  # (recv, 0 imu / 1 cloud, payload)
    for k in range(s.imu_stamp_ns.shape[0]):
        g, a = s.gyro[k], s.acc[k]
        msg = imu_t(
            header=header(int(s.imu_stamp_ns[k]), "unilidar_imu"),
            orientation=quat_t(x=0.0, y=0.0, z=0.0, w=1.0),
            orientation_covariance=zeros9,
            angular_velocity=vec_t(x=float(g[0]), y=float(g[1]), z=float(g[2])),
            angular_velocity_covariance=zeros9,
            linear_acceleration=vec_t(x=float(a[0]), y=float(a[1]), z=float(a[2])),
            linear_acceleration_covariance=zeros9,
        )
        events.append(
            (int(s.imu_recv_ns[k]), 0, bytes(ts.serialize_cdr(msg, "sensor_msgs/msg/Imu")))
        )
    for c in range(s.cloud_stamp_ns.shape[0]):
        lo, hi = int(s.offsets[c]), int(s.offsets[c + 1])
        rec = np.zeros(hi - lo, dtype=dtype)
        rec["x"], rec["y"], rec["z"] = s.xyz[lo:hi, 0], s.xyz[lo:hi, 1], s.xyz[lo:hi, 2]
        rec["intensity"] = s.intensity[lo:hi]
        rec["ring"] = s.ring[lo:hi]
        rec["time"] = s.time_s[lo:hi]
        msg = cloud_t(
            header=header(int(s.cloud_stamp_ns[c]), "unilidar_lidar"),
            height=1,
            width=hi - lo,
            fields=fields,
            is_bigendian=False,
            point_step=32,
            row_step=32 * (hi - lo),
            data=np.frombuffer(rec.tobytes(), dtype=np.uint8),
            is_dense=True,
        )
        events.append(
            (
                int(s.cloud_recv_ns[c]),
                1,
                bytes(ts.serialize_cdr(msg, "sensor_msgs/msg/PointCloud2")),
            )
        )
    events.sort(key=lambda e: (e[0], e[1]))
    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as w:
        ci = w.add_connection(imu_topic, "sensor_msgs/msg/Imu", typestore=ts)
        cc = w.add_connection(cloud_topic, "sensor_msgs/msg/PointCloud2", typestore=ts)
        for recv, kind, data in events:
            w.write(ci if kind == 0 else cc, recv, data)
