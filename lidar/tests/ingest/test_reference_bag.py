"""Ingest tests on the reference recording (spec sec:reference-bags).

Skipped, not failed, when the bag is absent (bags/ is not in git).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from twinlidar.ingest import load_ingest_config, run_ingest

from ..helpers import read_column, read_yaml

BAGS = Path(__file__).resolve().parents[3] / "bags"
NAME = "20261213_135323_test"


@pytest.fixture(scope="module")
def session(tmp_path_factory: pytest.TempPathFactory) -> Path:
    bag = BAGS / NAME
    if not (bag / "metadata.yaml").exists():
        pytest.skip(f"reference bag {NAME} not present in {BAGS}")
    out = tmp_path_factory.mktemp("ref")
    run_ingest(out, [bag], load_ingest_config())
    return out


def _meta(session: Path) -> dict[str, Any]:  # Any: YAML document
    return read_yaml(session / "ingest" / "meta.yaml")


def test_clock_scale_and_stream_agreement(session: Path) -> None:
    meta = _meta(session)
    clock = meta["clock"][0]
    assert len(clock["pieces"]) == 1
    scale = clock["pieces"][0]["scale"]
    assert 1.95 < scale < 2.05  # hardware clock at about half rate (sec:hw-clock)
    assert clock["cloud_scale_rel_diff"] < 1e-4  # IMU and cloud fits agree


def test_ordering_and_sorting(session: Path) -> None:
    meta = _meta(session)
    ordering = meta["ordering"]
    assert ordering["clouds"] == 136
    assert ordering["max_backward_s"] <= 5e-4
    t = read_column(session / "ingest" / "points.parquet", "t_ns")
    assert np.all(np.diff(t) >= 0)


def test_imu_rate_stable(session: Path) -> None:
    rates = _meta(session)["rates"]
    assert rates["imu_rate_stable"]
    assert abs(rates["points"]["rate_hz"] - 64_000) / 64_000 < 0.05


def test_stationary_acceleration_is_m_per_s2(session: Path) -> None:
    """Resolves the unit question of sec:gravity: |a| at rest is ~g, not ~1."""
    ss = _meta(session)["static_start"]
    assert ss["acc_unit_inferred"] == "m/s^2"
    assert ss["found"]  # eq:static-test with epsilons from this bag's noise
    assert abs(ss["acc_norm_m_s2"] - 9.80665) / 9.80665 < 0.05
