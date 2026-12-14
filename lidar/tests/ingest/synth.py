"""Small test-only generators of L2-like streams for the ingest tests.

These are not the Chapter 12 generator (a later stage); they reproduce only what
ingest needs: a hardware clock at a configurable rate, one-sided receive delays,
and clouds made of 300-return packets with boundary overlaps and dropped returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Float32, Float64, Int64

T0_NS: int = 1_797_000_000_000_000_000  # a host epoch in late 2026
H0_NS: int = 1_796_999_999_700_000_000  # hardware clock starts 0.3 s behind

# L2 field of view in L, measured on the reference bag (spec Table 3.1, sec:synthetic).
ELEV_MIN_DEG = -0.8
ELEV_MAX_DEG = 89.4


def fov_directions(rng: np.random.Generator, n: int) -> np.ndarray:
    """Unit ray directions in L, uniform over the L2's field of view (shape (n, 3)).

    Uniform in solid angle between the measured elevation limits; the real scan
    pattern is not uniform (open item in sec:synthetic).
    """
    z = rng.uniform(np.sin(np.radians(ELEV_MIN_DEG)), np.sin(np.radians(ELEV_MAX_DEG)), n)
    az = rng.uniform(0.0, 2.0 * np.pi, n)
    rxy = np.sqrt(1.0 - z * z)
    return np.c_[rxy * np.cos(az), rxy * np.sin(az), z]


@dataclass(frozen=True)
class SynthStreams:
    """Ground truth and recorded values of a synthetic L2 recording.

    Hardware stamps h relate to true host time T by T = T0 + a_true (h - H0).
    """

    a_true: float
    imu_true_ns: Int64[np.ndarray, " M"]
    imu_stamp_ns: Int64[np.ndarray, " M"]
    imu_recv_ns: Int64[np.ndarray, " M"]
    gyro: Float64[np.ndarray, "M 3"]
    acc: Float64[np.ndarray, "M 3"]
    cloud_stamp_ns: Int64[np.ndarray, " C"]
    cloud_recv_ns: Int64[np.ndarray, " C"]
    offsets: Int64[np.ndarray, " C1"]
    point_true_ns: Int64[np.ndarray, " P"]
    time_s: Float32[np.ndarray, " P"]
    xyz: Float32[np.ndarray, "P 3"]
    intensity: Float32[np.ndarray, " P"]


def delays(
    rng: np.random.Generator, n: int, mean_s: float = 1e-3, stall_prob: float = 0.002
) -> Int64[np.ndarray, " N"]:
    """Exponential transport delays (ns) plus occasional 10-50 ms stalls (Ch. 12 faults)."""
    d = rng.exponential(mean_s, n)
    stall = rng.random(n) < stall_prob
    d[stall] += rng.uniform(0.010, 0.050, int(stall.sum()))
    return np.rint(d * 1e9).astype(np.int64)


def packet_times(
    rng: np.random.Generator,
    n_packets: int,
    inc_s: float,
    packet_size: int = 300,
    max_overlap_s: float = 2e-4,
    max_drop: int = 30,
) -> Float64[np.ndarray, " N"]:
    """Per-point ``time`` offsets (s, hardware scale) of one cloud.

    Each packet's returns step by ``inc_s``; the next packet starts up to
    ``max_overlap_s`` before the previous one ends (a backward step) or slightly
    after it; a random number (<= max_drop) of returns per packet is dropped.
    """
    out: list[Float64[np.ndarray, " K"]] = []
    start = 0.0
    for _ in range(n_packets):
        t = start + inc_s * np.arange(packet_size)
        n_drop = int(rng.integers(0, max_drop + 1))
        keep = np.ones(packet_size, dtype=bool)
        if n_drop:
            keep[rng.choice(packet_size, n_drop, replace=False)] = False
        keep[0] = True
        out.append(t[keep])
        start = start + packet_size * inc_s + rng.uniform(-max_overlap_s, 5e-5)
    return np.concatenate(out) - 0.0


def make_streams(
    seed: int,
    duration_s: float = 20.0,
    a_true: float = 2.0,
    imu_rate_hz: float = 250.0,
    inc_hw_s: float = 7.7337e-6,
    packets_per_cloud: int = 18,
) -> SynthStreams:
    """A static L2 recording: IMU at rest (bias + noise), clouds in a room-sized shell."""
    rng = np.random.default_rng(seed)
    # IMU: true times at the nominal real rate.
    n_imu = int(duration_s * imu_rate_hz)
    imu_true = T0_NS + np.rint(np.arange(n_imu) / imu_rate_hz * 1e9).astype(np.int64)
    imu_stamp = H0_NS + np.rint((imu_true - T0_NS) / a_true).astype(np.int64)
    imu_recv = imu_true + delays(rng, n_imu)
    gyro = np.array([0.002, -0.001, 0.003]) + rng.normal(0, 0.004, (n_imu, 3))
    acc = np.array([0.0, 0.0, 9.80665]) + rng.normal(0, 0.05, (n_imu, 3))

    # Clouds: each spans packets_per_cloud packets on the hardware clock.
    packet_hw = 300 * inc_hw_s
    cloud_hw_s = packets_per_cloud * packet_hw
    n_cloud = int(duration_s / (cloud_hw_s * a_true)) - 1
    stamps: list[int] = []
    recvs: list[int] = []
    times: list[Float64[np.ndarray, " K"]] = []
    true_pts: list[Int64[np.ndarray, " K"]] = []
    for c in range(n_cloud):
        h_c = H0_NS + round(c * cloud_hw_s * 1e9)
        dt = packet_times(rng, packets_per_cloud, inc_hw_s)
        dt32 = dt.astype(np.float32)
        h_pts = h_c + np.rint(dt32.astype(np.float64) * 1e9).astype(np.int64)
        t_pts = T0_NS + np.rint((h_pts - H0_NS) * a_true).astype(np.int64)
        t_c = T0_NS + round((h_c - H0_NS) * a_true)
        stamps.append(h_c)
        # Published after the last packet arrives: end of cloud + delay.
        recvs.append(int(t_c + round(cloud_hw_s * a_true * 1e9)) + int(delays(rng, 1)[0]))
        times.append(dt32.astype(np.float64))
        true_pts.append(t_pts)
    counts = np.array([t.shape[0] for t in times], dtype=np.int64)
    p = int(counts.sum())
    dirs = fov_directions(rng, p)
    rng_m = rng.uniform(0.5, 6.0, p)
    xyz = (dirs * rng_m[:, None]).astype(np.float32)
    return SynthStreams(
        a_true=a_true,
        imu_true_ns=imu_true,
        imu_stamp_ns=imu_stamp,
        imu_recv_ns=imu_recv,
        gyro=gyro,
        acc=acc,
        cloud_stamp_ns=np.array(stamps, dtype=np.int64),
        cloud_recv_ns=np.array(recvs, dtype=np.int64),
        offsets=np.r_[0, np.cumsum(counts)].astype(np.int64),
        point_true_ns=np.concatenate(true_pts),
        time_s=np.concatenate(times).astype(np.float32),
        xyz=xyz,
        intensity=rng.integers(0, 256, p).astype(np.float32),
    )


def write_bag(path: Path, s: SynthStreams) -> None:
    """Write the streams as an MCAP rosbag2 in the L2 driver's message layout."""
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    t = ts.types
    Header = t["std_msgs/msg/Header"]
    Time = t["builtin_interfaces/msg/Time"]
    Vector3 = t["geometry_msgs/msg/Vector3"]
    Quaternion = t["geometry_msgs/msg/Quaternion"]
    Imu = t["sensor_msgs/msg/Imu"]
    PointField = t["sensor_msgs/msg/PointField"]
    PointCloud2 = t["sensor_msgs/msg/PointCloud2"]

    def header(ns: int, frame: str) -> Any:  # Any: rosbags message classes are generated
        return Header(
            stamp=Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000), frame_id=frame
        )

    fields: list[Any] = [  # Any: rosbags message classes are generated
        PointField(name="x", offset=0, datatype=7, count=1),
        PointField(name="y", offset=4, datatype=7, count=1),
        PointField(name="z", offset=8, datatype=7, count=1),
        PointField(name="intensity", offset=16, datatype=7, count=1),
        PointField(name="ring", offset=20, datatype=4, count=1),
        PointField(name="time", offset=24, datatype=7, count=1),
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
    events: list[tuple[int, str, bytes]] = []
    for k in range(s.imu_stamp_ns.shape[0]):
        msg = Imu(
            header=header(int(s.imu_stamp_ns[k]), "unilidar_imu"),
            orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
            orientation_covariance=zeros9,
            angular_velocity=Vector3(
                x=float(s.gyro[k, 0]), y=float(s.gyro[k, 1]), z=float(s.gyro[k, 2])
            ),
            angular_velocity_covariance=zeros9,
            linear_acceleration=Vector3(
                x=float(s.acc[k, 0]), y=float(s.acc[k, 1]), z=float(s.acc[k, 2])
            ),
            linear_acceleration_covariance=zeros9,
        )
        events.append(
            (int(s.imu_recv_ns[k]), "imu", bytes(ts.serialize_cdr(msg, "sensor_msgs/msg/Imu")))
        )
    for c in range(s.cloud_stamp_ns.shape[0]):
        a, b = int(s.offsets[c]), int(s.offsets[c + 1])
        rec = np.zeros(b - a, dtype=dtype)
        rec["x"], rec["y"], rec["z"] = s.xyz[a:b, 0], s.xyz[a:b, 1], s.xyz[a:b, 2]
        rec["intensity"] = s.intensity[a:b]
        rec["ring"] = 1
        rec["time"] = s.time_s[a:b]
        msg = PointCloud2(
            header=header(int(s.cloud_stamp_ns[c]), "unilidar_lidar"),
            height=1,
            width=b - a,
            fields=fields,
            is_bigendian=False,
            point_step=32,
            row_step=32 * (b - a),
            data=np.frombuffer(rec.tobytes(), dtype=np.uint8),
            is_dense=True,
        )
        events.append(
            (
                int(s.cloud_recv_ns[c]),
                "cloud",
                bytes(ts.serialize_cdr(msg, "sensor_msgs/msg/PointCloud2")),
            )
        )
    events.sort(key=lambda e: e[0])
    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as w:
        ci = w.add_connection("/unilidar/imu", "sensor_msgs/msg/Imu", typestore=ts)
        cc = w.add_connection("/unilidar/cloud", "sensor_msgs/msg/PointCloud2", typestore=ts)
        for recv, kind, data in events:
            w.write(ci if kind == "imu" else cc, recv, data)
