"""Reading recorded L2 bags with ``rosbags`` (no ROS runtime), spec sec:recorded.

Only this module reads bag files. It returns the raw streams exactly as recorded:
hardware header stamps, receive (log) times, and per-point fields on the
hardware time scale. The clock map and filtering happen later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Float32, Float64, Int64, UInt16

# sensor_msgs/PointField datatype codes -> numpy little-endian dtypes.
_POINTFIELD_DTYPES: dict[int, str] = {
    1: "<i1",
    2: "<u1",
    3: "<i2",
    4: "<u2",
    5: "<i4",
    6: "<u4",
    7: "<f4",
    8: "<f8",
}
_REQUIRED_FIELDS: tuple[str, ...] = ("x", "y", "z", "intensity", "ring", "time")


class BagFormatError(RuntimeError):
    """The bag lacks a topic or field the spec requires, or uses an unexpected layout."""


@dataclass(frozen=True)
class RawImu:
    """IMU stream as recorded (sec:recorded). Orientation is never read.

    Attributes:
        stamp_ns: header stamps (ns, hardware clock), shape (N,).
        recv_ns: bag log times (ns, host clock), shape (N,).
        gyro: angular velocity (rad/s, frame B), shape (N, 3).
        acc: linear acceleration (m/s^2, frame B), shape (N, 3).
    """

    stamp_ns: Int64[np.ndarray, " N"]
    recv_ns: Int64[np.ndarray, " N"]
    gyro: Float64[np.ndarray, "N 3"]
    acc: Float64[np.ndarray, "N 3"]


@dataclass(frozen=True)
class RawClouds:
    """Cloud stream as recorded, points concatenated over messages.

    Attributes:
        stamp_ns: cloud header stamps (ns, hardware clock), shape (M,).
        recv_ns: bag log times (ns, host clock), shape (M,).
        offsets: start index of each cloud's points, shape (M + 1,).
        xyz: point coordinates (m, frame L), shape (P, 3).
        intensity: as published (float32, 0..255), shape (P,).
        ring: ring index, shape (P,).
        time_s: per-point ``time`` field (s, hardware scale, relative to the stamp), shape (P,).
    """

    stamp_ns: Int64[np.ndarray, " M"]
    recv_ns: Int64[np.ndarray, " M"]
    offsets: Int64[np.ndarray, " M1"]
    xyz: Float32[np.ndarray, "P 3"]
    intensity: Float32[np.ndarray, " P"]
    ring: UInt16[np.ndarray, " P"]
    time_s: Float32[np.ndarray, " P"]


@dataclass(frozen=True)
class RawBag:
    """One bag's raw streams and the files they came from."""

    path: Path
    files: tuple[Path, ...]
    storage: str
    imu: RawImu
    clouds: RawClouds


def _stamp_ns(msg: Any) -> int:  # Any: rosbags messages are dynamically generated types
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def _norm_topic(topic: str) -> str:
    return "/" + topic.lstrip("/")


def _cloud_dtype(msg: Any) -> np.dtype[np.void]:  # Any: rosbags PointCloud2
    if bool(msg.is_bigendian):
        raise BagFormatError("big-endian PointCloud2 is not supported")
    fields = {str(f.name): (int(f.offset), int(f.datatype), int(f.count)) for f in msg.fields}
    missing = [n for n in _REQUIRED_FIELDS if n not in fields]
    if missing:
        raise BagFormatError(f"PointCloud2 lacks fields {missing}")
    names = list(_REQUIRED_FIELDS)
    formats: list[str] = []
    offsets: list[int] = []
    for n in names:
        off, dt, count = fields[n]
        if count != 1 or dt not in _POINTFIELD_DTYPES:
            raise BagFormatError(f"unsupported PointField {n}: datatype {dt}, count {count}")
        formats.append(_POINTFIELD_DTYPES[dt])
        offsets.append(off)
    return np.dtype(
        {"names": names, "formats": formats, "offsets": offsets, "itemsize": int(msg.point_step)}
    )


def read_bag(path: Path, cloud_topic: str, imu_topic: str) -> RawBag:
    """Read the cloud and IMU topics of one rosbag2 directory (MCAP or SQLite).

    Args:
        path: bag directory (containing ``metadata.yaml``).
        cloud_topic: PointCloud2 topic, with or without a leading slash.
        imu_topic: Imu topic, with or without a leading slash.

    Returns:
        The raw streams in bag (receive) order.
    """
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    cloud_topic = _norm_topic(cloud_topic)
    imu_topic = _norm_topic(imu_topic)

    imu_stamp: list[int] = []
    imu_recv: list[int] = []
    gyro: list[tuple[float, float, float]] = []
    acc: list[tuple[float, float, float]] = []
    c_stamp: list[int] = []
    c_recv: list[int] = []
    chunks: list[np.ndarray] = []
    with Reader(path) as reader:
        conns = [c for c in reader.connections if c.topic in (cloud_topic, imu_topic)]
        topics = {c.topic for c in conns}
        for wanted in (cloud_topic, imu_topic):
            if wanted not in topics:
                raise BagFormatError(f"{path}: topic {wanted} not found")
        for conn, recv, raw in reader.messages(connections=conns):
            msg: Any = typestore.deserialize_cdr(raw, conn.msgtype)  # Any: generated type
            if conn.topic == imu_topic:
                imu_stamp.append(_stamp_ns(msg))
                imu_recv.append(int(recv))
                w = msg.angular_velocity
                a = msg.linear_acceleration
                gyro.append((float(w.x), float(w.y), float(w.z)))
                acc.append((float(a.x), float(a.y), float(a.z)))
            else:
                n = int(msg.width) * int(msg.height)
                pts = np.frombuffer(
                    bytes(msg.data[: n * int(msg.point_step)]), dtype=_cloud_dtype(msg), count=n
                )
                c_stamp.append(_stamp_ns(msg))
                c_recv.append(int(recv))
                chunks.append(pts)

    # Hashed into provenance: the data files and metadata.yaml, which rosbags reads
    # to interpret them.
    data = sorted(p for p in path.iterdir() if p.suffix in (".mcap", ".db3"))
    meta = path / "metadata.yaml"
    files = (*data, meta) if meta.is_file() else tuple(data)
    suffixes = {p.suffix for p in data}
    storage = "mcap" if suffixes == {".mcap"} else "sqlite3" if suffixes == {".db3"} else "mixed"
    counts = np.array([c.shape[0] for c in chunks], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    if chunks:
        allp = np.concatenate(chunks)
        xyz = np.stack([allp["x"], allp["y"], allp["z"]], axis=1).astype(np.float32)
        intensity = allp["intensity"].astype(np.float32)
        ring = allp["ring"].astype(np.uint16)
        time_s = allp["time"].astype(np.float32)
    else:
        xyz = np.zeros((0, 3), np.float32)
        intensity = np.zeros(0, np.float32)
        ring = np.zeros(0, np.uint16)
        time_s = np.zeros(0, np.float32)
    imu = RawImu(
        np.array(imu_stamp, dtype=np.int64),
        np.array(imu_recv, dtype=np.int64),
        np.array(gyro, dtype=np.float64).reshape(-1, 3),
        np.array(acc, dtype=np.float64).reshape(-1, 3),
    )
    # Non-finite IMU readings would poison the static-start sums and the body-mask
    # rotations without tripping any timing check: the bag is rejected.
    bad = np.flatnonzero(~np.all(np.isfinite(np.c_[imu.gyro, imu.acc]), axis=1))
    if bad.shape[0]:
        raise BagFormatError(
            f"{path}: {bad.shape[0]} IMU messages with non-finite gyro or acceleration "
            f"(first at IMU message {bad[0]})"
        )
    clouds = RawClouds(
        np.array(c_stamp, dtype=np.int64),
        np.array(c_recv, dtype=np.int64),
        offsets,
        xyz,
        intensity,
        ring,
        time_s,
    )
    return RawBag(path, files, storage, imu, clouds)
