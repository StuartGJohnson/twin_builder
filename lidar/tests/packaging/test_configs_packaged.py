"""Default configs are found in a source checkout and in an installed wheel (PR #1 review)."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from twinlidar.config import default_config_dir

LIDAR = Path(__file__).resolve().parents[2]


def test_source_checkout_uses_lidar_configs() -> None:
    import twinlidar.config

    assert default_config_dir(Path(twinlidar.config.__file__)) == LIDAR / "configs"


def test_installed_layout_uses_package_configs(tmp_path: Path) -> None:
    """site-packages/twinlidar/config.py -> site-packages/twinlidar/configs."""
    pkg = tmp_path / "lib" / "python3.11" / "site-packages" / "twinlidar"
    (pkg / "configs").mkdir(parents=True)
    (pkg / "config.py").write_text("")
    assert default_config_dir(pkg / "config.py") == pkg / "configs"


@pytest.mark.slow
def test_wheel_contains_default_configs(tmp_path: Path) -> None:
    """A built wheel carries every configs/*.yaml as twinlidar/configs/*.yaml."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            str(LIDAR),
            "--no-build-isolation",
            "--no-deps",
            "-q",
            "-w",
            str(tmp_path),
        ],
        check=True,
    )
    (wheel,) = tmp_path.glob("twinlidar-*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    for cfg in (LIDAR / "configs").glob("*.yaml"):
        assert f"twinlidar/configs/{cfg.name}" in names
