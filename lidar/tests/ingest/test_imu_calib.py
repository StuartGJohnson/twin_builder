"""Accelerometer calibration tests, spec sec:imu-calib (eq:acc-calib)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from twinlidar.conventions import so3_exp
from twinlidar.ingest import load_ingest_config, run_ingest
from twinlidar.ingest.imu_calib import (
    CalibrationError,
    fit_acc_calibration,
    load_calibration,
    rest_pose_means,
    save_calibration,
)
from twinlidar.ingest.stage import run_imu_calibration

from ..helpers import read_yaml
from .synth import make_streams, write_bag

G = 9.80665
SCALE = np.array([1.031, 1.038, 1.036])  # ~3.5% high, as on our unit
BIAS = np.array([0.08, -0.05, 0.12])


def _pose_dirs() -> np.ndarray:
    """Gravity directions in B: six faces plus four oblique poses."""
    faces = np.vstack([np.eye(3), -np.eye(3)])
    obl = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]], dtype=np.float64)
    obl /= np.linalg.norm(obl, axis=1, keepdims=True)
    return np.vstack([faces, obl])


def _readings(dirs: np.ndarray) -> np.ndarray:
    return SCALE * (G * dirs) + BIAS


def test_recovers_scale_and_bias() -> None:
    rng = np.random.default_rng(0)
    means = _readings(_pose_dirs()) + rng.normal(0, 0.002, (10, 3))
    cal = fit_acc_calibration(means, G, serial="L2-TEST")
    np.testing.assert_allclose(cal.scale, SCALE, atol=5e-4)
    np.testing.assert_allclose(cal.bias, BIAS, atol=5e-3)
    assert cal.residual_rms_m_s2 < 0.02
    np.testing.assert_allclose(np.linalg.norm(cal.apply(means), axis=1), G, atol=0.01)


def test_too_few_poses_rejected() -> None:
    with pytest.raises(CalibrationError):
        fit_acc_calibration(_readings(_pose_dirs()[:5]), G)


def test_degenerate_poses_rejected() -> None:
    """Six readings of the same face cannot separate scale from bias."""
    with pytest.raises(CalibrationError):
        fit_acc_calibration(_readings(np.tile([[0.0, 0.0, 1.0]], (6, 1))), G)


def test_file_roundtrip(tmp_path: Path) -> None:
    cal = fit_acc_calibration(_readings(_pose_dirs()), G, serial="L2-TEST")
    save_calibration(tmp_path / "cal.yaml", cal)
    back = load_calibration(tmp_path / "cal.yaml")
    assert back.serial == "L2-TEST"
    np.testing.assert_allclose(back.scale, cal.scale)
    np.testing.assert_allclose(back.bias, cal.bias)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("acc_scale", [1.0, 0.0, 1.0]),
        ("acc_scale", [1.0, -1.0, 1.0]),
        ("acc_scale", [1.0, float("nan"), 1.0]),
        ("acc_bias_m_s2", [0.0, float("inf"), 0.0]),
        ("residual_rms_m_s2", float("nan")),
        ("residual_rms_m_s2", -0.01),
        ("n_poses", 5),
        ("gravity_m_s2", 0.0),
    ],
)
def test_invalid_calibration_file_rejected(tmp_path: Path, field: str, value: object) -> None:
    """Zero/negative scales, non-finite values or too few poses are rejected on load."""
    from twinlidar import _libs

    cal = fit_acc_calibration(_readings(_pose_dirs()), G, serial="L2-TEST")
    good = tmp_path / "cal.yaml"
    save_calibration(good, cal)
    data = _libs.yaml_safe().load(good.read_text())
    data[field] = value
    bad = tmp_path / "bad.yaml"
    _libs.yaml_safe().dump(data, bad)
    with pytest.raises(CalibrationError, match=field):
        load_calibration(bad)


def _calibration_stream(
    seed: int, still_s: float = 6.0, move_s: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """IMU at 250 Hz: rest in each pose for still_s, rotating between poses for move_s.

    Rest noise matches the reference L2's eq:static-test statistics (see test_static_start).
    """
    rng = np.random.default_rng(seed)
    dirs = _pose_dirs()
    n_still, n_move = int(still_s * 250), int(move_s * 250)
    gyro: list[np.ndarray] = []
    acc: list[np.ndarray] = []
    for i, d in enumerate(dirs):
        gyro.append(rng.normal(0, 0.035, (n_still, 3)))
        acc.append(_readings(d[None, :]) + rng.normal(0, 0.058, (n_still, 3)))
        if i + 1 < len(dirs):
            w = 0.8 * np.sin(np.linspace(0, np.pi, n_move))[:, None] * np.array([1.0, 0.5, 0.2])
            gyro.append(w + rng.normal(0, 0.035, (n_move, 3)))
            mid = so3_exp(np.array([0.3, 0.2, 0.0])) @ d
            acc.append(_readings(mid[None, :]) + rng.normal(0, 1.5, (n_move, 3)))
    g = np.vstack(gyro)
    a = np.vstack(acc)
    t: np.ndarray = (np.arange(int(g.shape[0])) * 4_000_000).astype(np.int64)
    return t, g, a, dirs


def test_rest_pose_means_finds_every_pose() -> None:
    cfg = load_ingest_config()
    ss = cfg.static_start
    t, g, a, dirs = _calibration_stream(1)
    means = rest_pose_means(
        t,
        g,
        a,
        window_s=ss.window_s,
        n_subwindows=ss.n_subwindows,
        eps_gyro_rad_s=ss.eps_gyro_rad_s,
        eps_acc_m_s2=ss.eps_acc_m_s2,
        max_norm_fraction=cfg.imu_calibration.pose_norm_fraction,
        max_gap_s=ss.max_gap_s,
        gravity_m_s2=G,
        min_pose_s=cfg.imu_calibration.min_pose_s,
    )
    assert means.shape == (dirs.shape[0], 3)
    np.testing.assert_allclose(means, _readings(dirs), atol=0.05)


def test_rest_pose_never_spans_a_gap() -> None:
    """Two short rests either side of a gap do not form one long calibration pose."""
    cfg = load_ingest_config()
    ss = cfg.static_start
    rng = np.random.default_rng(3)
    t = np.r_[np.arange(75) * 4_000_000, 6_000_000_000 + np.arange(75) * 4_000_000]
    gyro = rng.normal(0, 0.035, (150, 3))
    acc = _readings(np.array([[0.0, 0.0, 1.0]])) + rng.normal(0, 0.058, (150, 3))
    means = rest_pose_means(
        t.astype(np.int64),
        gyro,
        acc,
        window_s=ss.window_s,
        n_subwindows=ss.n_subwindows,
        eps_gyro_rad_s=ss.eps_gyro_rad_s,
        eps_acc_m_s2=ss.eps_acc_m_s2,
        max_norm_fraction=cfg.imu_calibration.pose_norm_fraction,
        max_gap_s=ss.max_gap_s,
        gravity_m_s2=G,
        min_pose_s=cfg.imu_calibration.min_pose_s,
    )
    assert means.shape[0] == 0


def test_calibration_bag_then_calibrated_ingest(tmp_path: Path) -> None:
    """imu-calib on a synthetic calibration bag, then ingest with the file (sec:imu-calib)."""
    t, g, a, _ = _calibration_stream(2)
    base = make_streams(seed=21, duration_s=t.shape[0] / 250.0)
    n = min(base.imu_stamp_ns.shape[0], t.shape[0])
    calib_streams = replace(
        base,
        imu_true_ns=base.imu_true_ns[:n],
        imu_stamp_ns=base.imu_stamp_ns[:n],
        imu_recv_ns=base.imu_recv_ns[:n],
        gyro=g[:n],
        acc=a[:n],
    )
    bag = tmp_path / "calib"
    write_bag(bag, calib_streams)
    cfg = load_ingest_config()
    cal = run_imu_calibration(bag, cfg, "L2-TEST")
    np.testing.assert_allclose(cal.scale, SCALE, atol=2e-3)
    np.testing.assert_allclose(cal.bias, BIAS, atol=0.03)
    cal_file = tmp_path / "l2_cal.yaml"
    save_calibration(cal_file, cal)

    # A resting recording with the same accelerometer errors, ingested with the file.
    rest = make_streams(seed=22, duration_s=5.0)
    rest = replace(rest, acc=SCALE * rest.acc + BIAS)
    rbag = tmp_path / "rest"
    write_bag(rbag, rest)
    cfg_cal = replace(cfg, imu_calibration=replace(cfg.imu_calibration, file=str(cal_file)))
    session = tmp_path / "session"
    run_ingest(session, [rbag], cfg_cal)
    meta = read_yaml(session / "ingest" / "meta.yaml")
    assert meta["acc_calibration"]["serial"] == "L2-TEST"
    assert "no_acc_calibration" not in meta["health_flags"]
    assert abs(meta["static_start"]["acc_norm_m_s2"] - G) < 0.02
    assert np.linalg.norm(meta["static_start"]["acc_bias_m_s2"]) < 0.02
    # Provenance hashes the calibration file with the bag files.
    from twinlidar.provenance import sha256_file

    prov = read_yaml(session / "ingest" / "provenance.yaml")
    hashed = {i["path"]: i["sha256"] for i in prov["inputs"]}
    assert hashed[str(cal_file.resolve())] == sha256_file(cal_file)
