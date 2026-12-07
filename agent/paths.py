"""Runtime path resolution for source checkouts and packaged desktop binaries."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when executing inside a frozen desktop bundle (e.g. PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Return the read-only bundle root containing config, migrations, and static web assets."""
    override = os.environ.get("TRAVEL_AGENT_RESOURCE_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    meipass = getattr(sys, "_MEIPASS", None)
    if is_frozen() and meipass:
        return Path(meipass).resolve()
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def data_root() -> Path:
    """Return the writable directory for .env, SQLite databases, traces, and user settings."""
    override = os.environ.get("TRAVEL_AGENT_DATA_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / ".portable").exists():
            return exe_dir
        base = os.environ.get("LOCALAPPDATA", "").strip()
        return (Path(base) if base else Path.home()) / "TravelAgent"
    return resource_root()


def env_file_path() -> Path:
    return data_root() / ".env"


def user_settings_path() -> Path:
    return data_root() / "data" / "user_settings.json"


def _pytest_chdir_relative(name: str) -> Path:
    """Honor pytest chdir isolation while keeping frozen .exe and explicit data roots safe."""
    if (
        os.environ.get("PYTEST_CURRENT_TEST")
        and not os.environ.get("TRAVEL_AGENT_DATA_ROOT", "").strip()
        and not is_frozen()
        and Path.cwd().resolve() != resource_root()
    ):
        return Path(name)
    return data_root() / name


def artifacts_dir() -> Path:
    return _pytest_chdir_relative("artifacts")


def runs_dir() -> Path:
    return _pytest_chdir_relative("runs")


def resolve_data_path(
    raw: str | Path | None,
    *,
    default_relative: str | Path,
    default_setting: str | None = None,
    effective_root: Path | None = None,
) -> Path:
    """Resolve a writable path dynamically against the active data root."""
    root = effective_root if effective_root is not None else data_root()
    rel = Path(default_relative)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return (root / rel).resolve()
    raw_str = str(raw).strip()
    if default_setting is not None and raw_str == default_setting:
        return (root / rel).resolve()
    candidate = Path(raw_str).expanduser()
    if candidate == rel or not candidate.is_absolute():
        return (root / candidate).resolve()
    return candidate.resolve()

