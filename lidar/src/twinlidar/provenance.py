"""Stage provenance (spec sec:artefacts): config, repository commit, input hashes."""

from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import twinlidar
from twinlidar import _libs


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_commit(repo_dir: Path) -> dict[str, str | bool]:
    """Commit hash of the repository containing ``repo_dir`` and whether it is dirty."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": True}
    return {"commit": head, "dirty": bool(status)}


def write_yaml(path: Path, data: dict[str, Any]) -> None:  # Any: plain YAML data
    """Write a plain mapping as block-style YAML."""
    yaml = _libs.yaml_safe()
    yaml.default_flow_style = None  # block mappings, flow-style leaf lists
    with path.open("w") as fh:
        yaml.dump(data, fh)


def write_provenance(
    out_dir: Path,
    stage: str,
    config: dict[str, Any],
    inputs: list[Path],  # Any: YAML data
) -> None:
    """Write ``<out_dir>/provenance.yaml`` for a stage run."""
    write_yaml(
        out_dir / "provenance.yaml",
        {
            "stage": stage,
            "twinlidar_version": twinlidar.__version__,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "repository": git_commit(Path(__file__).resolve().parent),
            "config": config,
            "inputs": [{"path": str(p.resolve()), "sha256": sha256_file(p)} for p in inputs],
        },
    )
