"""Loading stage configs (``configs/<stage>.yaml``) into frozen dataclasses.

Defaults live in YAML, not in code (lidar/CLAUDE.md). A user file given with
``--config`` overrides the defaults key by key; unknown keys are errors.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

from twinlidar import _libs

T = TypeVar("T")


def default_config_dir(module_file: Path) -> Path:
    """Directory of the default stage configs (``configs/<stage>.yaml``).

    In a source checkout (lidar/src/twinlidar/config.py, editable install) this is
    lidar/configs, the single source of truth. In an installed wheel it is the
    copy CMake installs into the package (twinlidar/configs).
    """
    package = module_file.resolve().parent
    checkout = package.parents[1]
    if (checkout / "pyproject.toml").is_file() and (checkout / "configs").is_dir():
        return checkout / "configs"
    return package / "configs"


DEFAULT_CONFIG_DIR: Path = default_config_dir(Path(__file__))


class ConfigError(ValueError):
    """A config file is malformed, has unknown keys or values of the wrong type."""


def load_yaml(path: Path) -> dict[str, Any]:  # Any: YAML documents are untyped
    """Read a YAML mapping (safe loader)."""
    data: object = _libs.yaml_safe().load(path.read_text())
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return typing.cast(dict[str, Any], data)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:  # Any: YAML
    """Return ``base`` with ``override`` applied recursively; unknown keys are errors."""
    out = dict(base)
    for key, value in override.items():
        if key not in base:
            raise ConfigError(f"unknown config key '{key}'")
        if isinstance(base[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(
                typing.cast(dict[str, Any], base[key]), typing.cast(dict[str, Any], value)
            )
        else:
            out[key] = value
    return out


def _convert(tp: Any, value: Any, where: str) -> Any:  # Any: runtime type dispatch
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping")
        return from_dict(tp, typing.cast(dict[str, Any], value), where)
    if origin is tuple:
        args = typing.get_args(tp)
        if not isinstance(value, list | tuple):
            raise ConfigError(f"{where}: expected a list")
        seq: list[Any] = list(typing.cast(list[Any] | tuple[Any, ...], value))
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], v, f"{where}[{i}]") for i, v in enumerate(seq))
        if len(args) != len(seq):
            raise ConfigError(f"{where}: expected {len(args)} items, got {len(seq)}")
        return tuple(
            _convert(a, v, f"{where}[{i}]") for i, (a, v) in enumerate(zip(args, seq, strict=True))
        )
    if origin in (typing.Union, types.UnionType):
        errors: list[str] = []
        for arm in typing.get_args(tp):
            if arm is type(None) and value is None:
                return None
            try:
                return _convert(arm, value, where)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError(f"{where}: {value!r} matches no type ({'; '.join(errors)})")
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true/false, got {value!r}")
        return value
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported config type {tp!r}")


def from_dict(cls: type[T], data: dict[str, Any], where: str = "config") -> T:  # Any: YAML
    """Build the frozen dataclass ``cls`` from a mapping, checking keys and types."""
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    missing = names - set(data)
    if missing:
        raise ConfigError(f"{where}: missing keys {sorted(missing)}")
    kwargs = {k: _convert(hints[k], v, f"{where}.{k}") for k, v in data.items()}
    return cls(**kwargs)


def to_dict(obj: object) -> dict[str, Any]:  # Any: plain YAML-ready data
    """Convert a config dataclass back to plain lists and dicts (for provenance)."""
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise TypeError("expected a dataclass instance")

    def plain(v: Any) -> Any:  # Any: recursive plain-data conversion
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            return {f.name: plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
        if isinstance(v, tuple):
            return [plain(x) for x in typing.cast(tuple[Any, ...], v)]
        return v

    return typing.cast(dict[str, Any], plain(obj))


def load_stage_config(
    cls: type[T], stage: str, override: Path | None = None, config_dir: Path = DEFAULT_CONFIG_DIR
) -> T:
    """Load ``<config_dir>/<stage>.yaml``, apply ``override`` if given, return ``cls``."""
    data = load_yaml(config_dir / f"{stage}.yaml")
    if override is not None:
        data = deep_merge(data, load_yaml(override))
    return from_dict(cls, data, stage)
