"""End-to-end ingest of a synthetic MCAP bag (implementation box "ingest")."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from twinlidar.ingest import load_ingest_config, run_ingest
from twinlidar.ingest.bag import BagFormatError, read_bag

from ..helpers import read_column, read_yaml
from .synth import SynthStreams, make_streams, write_bag


@pytest.fixture(scope="module")
def ingested(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, SynthStreams]:
    root = tmp_path_factory.mktemp("synth")
    streams = make_streams(seed=11, duration_s=20.0, a_true=2.0)
    bag = root / "20261213_000000_synth"
    write_bag(bag, streams)
    session = root / "session"
    run_ingest(session, [bag], load_ingest_config())
    return session, streams


def test_point_times_recover_generator(ingested: tuple[Path, SynthStreams]) -> None:
    """Re-projecting through eq:point-time (with the clock map) recovers the true times."""
    session, s = ingested
    pts = session / "ingest" / "points.parquet"
    t = read_column(pts, "t_ns")
    xyz = np.c_[read_column(pts, "x"), read_column(pts, "y"), read_column(pts, "z")]
    # Match stored points to generator points by coordinates (exact float32 copies).
    gen = s.xyz
    r = np.linalg.norm(gen.astype(np.float64), axis=1)
    keep = (r >= 0.3) & (r <= 30.0)
    true = s.point_true_ns[keep]
    gen_k = gen[keep]
    order_gen = np.lexsort((gen_k[:, 2], gen_k[:, 1], gen_k[:, 0]))
    order_st = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
    np.testing.assert_array_equal(xyz[order_st], gen_k[order_gen])
    err = np.abs(t[order_st] - true[order_gen]) * 1e-9
    assert err.max() < 20e-6, err.max()


def test_stored_times_non_decreasing(ingested: tuple[Path, SynthStreams]) -> None:
    session, _ = ingested
    t = read_column(session / "ingest" / "points.parquet", "t_ns")
    assert np.all(np.diff(t) >= 0)
    ti = read_column(session / "ingest" / "imu.parquet", "t_ns")
    assert np.all(np.diff(ti) >= 0)


def test_meta_clock_and_rates(ingested: tuple[Path, SynthStreams]) -> None:
    session, _ = ingested
    meta = read_yaml(session / "ingest" / "meta.yaml")
    piece = meta["clock"][0]["pieces"][0]
    assert abs(piece["scale"] - 2.0) / 2.0 < 1e-5
    assert meta["clock"][0]["cloud_scale_rel_diff"] < 1e-4
    assert meta["stamp_source"] == "hardware"
    assert meta["rates"]["imu_rate_stable"]  # IMU rate stable to +-5%
    assert abs(meta["rates"]["imu"]["rate_hz"] - 250.0) < 2.5
    assert abs(meta["rates"]["points"]["rate_hz"] - 64_000) / 64_000 < 0.1
    assert meta["static_start"]["found"]
    assert len(meta["static_start"]["acc_bias_m_s2"]) == 3
    assert meta["acc_calibration"] is None
    assert "no_acc_calibration" in meta["health_flags"]
    sizes = read_column(session / "ingest" / "clouds.parquet", "backward_sizes_s")
    n_back = read_column(session / "ingest" / "clouds.parquet", "n_backward")
    assert [len(x) for x in sizes] == n_back.tolist()
    assert meta["static_start"]["acc_unit_inferred"] == "m/s^2"
    assert (session / "ingest" / "provenance.yaml").exists()
    assert (session / "ingest" / "body_mask.npz").exists()


def test_large_backward_step_drops_packets_and_flags(tmp_path: Path) -> None:
    """sec:point-time: an ordering error drops the affected packets, counted and flagged."""
    s = make_streams(seed=12, duration_s=3.0)
    t = s.time_s.astype(np.float64)
    a = int(s.offsets[3])
    t[a + 900 : int(s.offsets[4])] -= 8e-4  # 0.8 ms backward step inside cloud 3
    s = replace(s, time_s=t.astype(np.float32))
    bag = tmp_path / "bad"
    write_bag(bag, s)
    session = tmp_path / "session"
    run_ingest(session, [bag], load_ingest_config())  # completes
    meta = read_yaml(session / "ingest" / "meta.yaml")
    n_drop = meta["counts"]["points_dropped_ordering"]
    assert 250 <= n_drop <= 1200  # one or two packets of cloud 3, nothing else
    assert meta["ordering"]["errors"] >= 1
    assert "cloud 3" in meta["ordering"]["first_errors"][0]
    assert "ordering_drops" in meta["health_flags"]  # > 0.1 % of ~190k returns
    stored = meta["counts"]["points"] + meta["counts"]["points_dropped_range"]
    assert stored + n_drop == s.time_s.shape[0]


def test_disabled_mask_removes_stale_artifact(tmp_path: Path) -> None:
    """Re-running with body_mask.enabled false leaves no body_mask.npz from the earlier run."""
    bag = tmp_path / "bag"
    write_bag(bag, make_streams(seed=13, duration_s=3.0))
    session = tmp_path / "session"
    cfg = load_ingest_config()
    run_ingest(session, [bag], cfg)
    assert (session / "ingest" / "body_mask.npz").exists()
    off = replace(cfg, body_mask=replace(cfg.body_mask, enabled=False))
    run_ingest(session, [bag], off)
    assert not (session / "ingest" / "body_mask.npz").exists()
    assert not read_column(session / "ingest" / "points.parquet", "sensor_fixed").any()


@pytest.mark.parametrize(("n_bad", "flagged"), [(1, False), (5, True)])
def test_corrupt_imu_stamps_dropped_and_flagged_above_limit(
    tmp_path: Path, n_bad: int, flagged: bool
) -> None:
    """Messages fitting no clock piece are dropped and counted; flagged above 0.1 % (sec:hw-clock).

    The bad stamps are one contiguous burst with a different jump each, so each is
    a one-message piece that cannot be fitted, and the good data stays in two pieces.
    """
    s = make_streams(seed=14, duration_s=4.0)  # 1000 IMU messages: 1 is 0.1 %, 5 is 0.5 %
    stamps = s.imu_stamp_ns.copy()
    stamps[500 : 500 + n_bad] += 3_000 * 10**9 * np.arange(1, n_bad + 1)
    bag = tmp_path / "bag"
    write_bag(bag, replace(s, imu_stamp_ns=stamps))
    session = tmp_path / "session"
    run_ingest(session, [bag], load_ingest_config())
    meta = read_yaml(session / "ingest" / "meta.yaml")
    assert meta["clock_unassigned"] == {"imu": n_bad, "clouds": 0}
    assert ("clock_unassigned_messages" in meta["health_flags"]) == flagged
    t = read_column(session / "ingest" / "imu.parquet", "t_ns")
    assert t.shape[0] == s.imu_stamp_ns.shape[0] - n_bad
    assert np.all(np.diff(t) > 0)


def test_cloud_scale_checked_per_clock_piece(tmp_path: Path) -> None:
    """A hardware-clock jump splits the map; the cloud scale is fitted per piece, not across it."""
    s = make_streams(seed=15, duration_s=8.0)
    jump = 100 * 10**9  # hardware clock jumps 100 s forward half way through
    t_mid = int(s.imu_true_ns[0]) + 4 * 10**9
    imu_stamp = s.imu_stamp_ns + np.where(s.imu_true_ns > t_mid, jump, 0)
    cloud_true = s.point_true_ns[s.offsets[:-1]]
    cloud_stamp = s.cloud_stamp_ns + np.where(cloud_true > t_mid, jump, 0)
    bag = tmp_path / "bag"
    write_bag(bag, replace(s, imu_stamp_ns=imu_stamp, cloud_stamp_ns=cloud_stamp))
    session = tmp_path / "session"
    run_ingest(session, [bag], load_ingest_config())
    meta = read_yaml(session / "ingest" / "meta.yaml")
    assert len(meta["clock"][0]["pieces"]) == 2
    assert meta["clock"][0]["cloud_scale_rel_diff"] < 1e-4
    assert "clock_reset" in meta["health_flags"]
    assert "cloud_imu_scale_disagree" not in meta["health_flags"]
    t = read_column(session / "ingest" / "points.parquet", "t_ns")
    r = np.linalg.norm(s.xyz.astype(np.float64), axis=1)
    true = s.point_true_ns[(r >= 0.3) & (r <= 30.0)]  # the default range filter
    err = np.abs(np.sort(t) - np.sort(true))
    assert err.max() < 200_000  # 0.2 ms: both epochs mapped


def test_scattered_imu_glitches_dropped_exactly(tmp_path: Path) -> None:
    """Scattered stamp glitches drop only themselves; the clock stays one piece (sec:hw-clock)."""
    s = make_streams(seed=16, duration_s=4.0)
    stamps = s.imu_stamp_ns.copy()
    stamps[500 : 500 + 37 * 5 : 37] += 3_000 * 10**9 * np.arange(1, 6)
    bag = tmp_path / "bag"
    write_bag(bag, replace(s, imu_stamp_ns=stamps))
    session = tmp_path / "session"
    run_ingest(session, [bag], load_ingest_config())
    meta = read_yaml(session / "ingest" / "meta.yaml")
    assert len(meta["clock"][0]["pieces"]) == 1
    assert meta["clock_unassigned"] == {"imu": 5, "clouds": 0}
    assert "clock_unassigned_messages" in meta["health_flags"]  # 0.5 % > 0.1 %


def test_bag_with_every_cloud_unassigned_does_not_abort_session(tmp_path: Path) -> None:
    """One bag's clouds all fit no clock piece: they are counted, the session still ingests."""
    good = make_streams(seed=17, duration_s=4.0)
    bad = make_streams(seed=18, duration_s=4.0)
    shift = 10 * 10**9  # the second bag is recorded 10 s later
    bad = replace(
        bad,
        imu_recv_ns=bad.imu_recv_ns + shift,
        cloud_recv_ns=bad.cloud_recv_ns + shift,
        cloud_stamp_ns=bad.cloud_stamp_ns + 3_000 * 10**9,  # every cloud stamp corrupt
    )
    write_bag(tmp_path / "good", good)
    write_bag(tmp_path / "bad", bad)
    session = tmp_path / "session"
    run_ingest(session, [tmp_path / "good", tmp_path / "bad"], load_ingest_config())
    meta = read_yaml(session / "ingest" / "meta.yaml")
    assert meta["clock_unassigned"] == {"imu": 0, "clouds": bad.cloud_stamp_ns.shape[0]}
    assert "clock_unassigned_messages" in meta["health_flags"]
    assert meta["clock"][1]["cloud_residuals"]["count"] == 0


@pytest.mark.parametrize("field", ["gyro", "acc"])
def test_non_finite_imu_reading_rejected(tmp_path: Path, field: str) -> None:
    """A NaN gyro or acceleration reading is a bag format error, not silent poison."""
    s = make_streams(seed=19, duration_s=2.0)
    values = getattr(s, field).copy()
    values[123, 1] = np.nan
    write_bag(tmp_path / "bag", replace(s, **{field: values}))
    cfg = load_ingest_config()
    with pytest.raises(BagFormatError, match="non-finite gyro or acceleration"):
        read_bag(tmp_path / "bag", cfg.topics.cloud, cfg.topics.imu)


def test_point_health_measured_before_range_filter(tmp_path: Path) -> None:
    """Returns outside the range limits were still delivered: no point_rate_low for them."""
    s = make_streams(seed=20, duration_s=4.0)
    write_bag(tmp_path / "bag", s)
    cfg = load_ingest_config()
    r = np.linalg.norm(s.xyz.astype(np.float64), axis=1)
    max_m = float(np.quantile(r, 0.5))  # range-filter half of the returns
    cfg = replace(cfg, ranges=replace(cfg.ranges, max_m=max_m))
    session = tmp_path / "session"
    run_ingest(session, [tmp_path / "bag"], cfg)
    meta = read_yaml(session / "ingest" / "meta.yaml")
    assert meta["counts"]["points_dropped_range"] > 0.4 * r.shape[0]
    assert "point_rate_low" not in meta["health_flags"]
    assert meta["rates"]["points"]["rate_ok"]


def test_bag_metadata_hashed_in_provenance(tmp_path: Path) -> None:
    """metadata.yaml tells rosbags how to read the bag, so provenance hashes it."""
    from twinlidar.provenance import sha256_file

    bag = tmp_path / "bag"
    write_bag(bag, make_streams(seed=21, duration_s=2.0))
    session = tmp_path / "session"
    run_ingest(session, [bag], load_ingest_config())
    prov = read_yaml(session / "ingest" / "provenance.yaml")
    hashed = {i["path"]: i["sha256"] for i in prov["inputs"]}
    meta = bag / "metadata.yaml"
    assert hashed[str(meta.resolve())] == sha256_file(meta)
    assert any(p.endswith(".mcap") for p in hashed)
