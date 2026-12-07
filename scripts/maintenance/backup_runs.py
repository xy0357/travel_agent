"""Back up, verify, and restore local travel-agent data without overwriting files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import warnings
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote

DATABASE_NAME = "runs.sqlite3"
MANIFEST_NAME = "manifest.json"
FORMAT = "run-sqlite-backup-v1"
REQUIRED_TABLES = frozenset({"run_sessions", "runs", "run_events"})
PROJECT_FORMAT = "travel-agent-project-backup-v1"
PROJECT_MANIFEST = "project-manifest.json"
DATABASE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})
EXCLUDED_ARTIFACT_DIRS = frozenset({"rednote-appdata", "rednote-browser", "rednote-browser.lock"})
DEFAULT_PROJECT_DATABASES: tuple[Path, ...] = (
    Path("data/run_jobs.db"),
    Path("data/memory.db"),
    Path("data/external_rate_limits.sqlite3"),
    Path("data/source_status.sqlite3"),
    Path("data/external_quotas.sqlite3"),
    Path("data/user_settings.json"),
)


def _env_value_from_dotenv(dotenv_path: Path, key: str) -> str:
    if not dotenv_path.is_file():
        return ""
    try:
        lines = dotenv_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    prefix = f"{key}="
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or not line.startswith(prefix):
            continue
        value = line[len(prefix) :].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        return value.strip()
    return ""


def _configured_run_db(project_root: Path | None = None) -> Path:
    env_val = os.environ.get("AGENT_RUN_DB_PATH", "").strip()
    if env_val:
        return Path(env_val)
    if project_root is not None:
        dotenv_val = _env_value_from_dotenv(Path(project_root) / ".env", "AGENT_RUN_DB_PATH")
        if dotenv_val:
            return Path(dotenv_val)
    else:
        try:
            from agent.config import configured_env

            raw = configured_env("AGENT_RUN_DB_PATH", "run_db_path").strip()
            if raw:
                return Path(raw)
        except ImportError:
            repo_root = Path(__file__).resolve().parents[2]
            dotenv_val = _env_value_from_dotenv(repo_root / ".env", "AGENT_RUN_DB_PATH")
            if dotenv_val:
                return Path(dotenv_val)
    return Path("data/run_jobs.db")


def _connect_readonly(path: Path, *, immutable: bool = False) -> sqlite3.Connection:
    if not path.is_file():
        raise ValueError("SQLite database does not exist")
    suffix = "&immutable=1" if immutable else ""
    uri = f"file:{quote(path.resolve().as_posix(), safe='/')}?mode=ro{suffix}"
    return sqlite3.connect(uri, uri=True, timeout=5)


def _check_database(path: Path) -> None:
    with closing(_connect_readonly(path, immutable=True)) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
        if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("SQLite foreign key check failed")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not REQUIRED_TABLES <= tables:
            raise ValueError("SQLite run schema is incomplete")


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _new_dir(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output directory already exists: {path}")
    path.mkdir()


def backup(db: Path, output_dir: Path) -> dict[str, str | int]:
    db = Path(db)
    output_dir = Path(output_dir)
    # Check the source before creating an output directory, without initializing a new DB.
    with closing(_connect_readonly(db)) as source:
        _new_dir(output_dir)
        image = output_dir / DATABASE_NAME
        with closing(sqlite3.connect(image)) as destination:
            source.backup(destination)
            destination.execute("PRAGMA journal_mode=DELETE")
            destination.commit()
        _check_database(image)
        manifest: dict[str, str | int] = {
            "format": FORMAT,
            "database": DATABASE_NAME,
            "size_bytes": image.stat().st_size,
            "sha256": _digest(image),
        }
        (output_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return manifest


def verify(backup_dir: Path) -> dict[str, str | int]:
    backup_dir = Path(backup_dir)
    manifest_path = backup_dir / MANIFEST_NAME
    image = backup_dir / DATABASE_NAME
    if manifest_path.is_symlink() or image.is_symlink():
        raise ValueError("backup files must not be symlinks")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != {
        "format", "database", "size_bytes", "sha256"
    }:
        raise ValueError("invalid backup manifest")
    if (manifest["format"] != FORMAT or manifest["database"] != DATABASE_NAME
            or type(manifest["size_bytes"]) is not int or manifest["size_bytes"] <= 0
            or not isinstance(manifest["sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", manifest["sha256"]) is None):
        raise ValueError("invalid backup manifest")
    if not image.is_file() or image.stat().st_size != manifest["size_bytes"]:
        raise ValueError("backup size mismatch")
    if _digest(image) != manifest["sha256"]:
        raise ValueError("backup SHA-256 mismatch")
    _check_database(image)
    return manifest


def restore(backup_dir: Path, output_dir: Path) -> Path:
    backup_dir = Path(backup_dir)
    output_dir = Path(output_dir)
    manifest = verify(backup_dir)
    _new_dir(output_dir)
    image = output_dir / DATABASE_NAME
    with (backup_dir / DATABASE_NAME).open("rb") as source, image.open("xb") as destination:
        shutil.copyfileobj(source, destination)
    if image.stat().st_size != manifest["size_bytes"] or _digest(image) != manifest["sha256"]:
        raise ValueError("restored database checksum mismatch")
    _check_database(image)
    return image


def _relative_source(project_root: Path, source: Path) -> tuple[Path, Path]:
    source = source if source.is_absolute() else project_root / source
    try:
        relative = source.absolute().relative_to(project_root)
    except ValueError as error:
        raise ValueError("project backup sources must stay inside project root") from error
    if not relative.parts or any(part in {".", ".."} for part in relative.parts):
        raise ValueError("invalid project backup source path")
    current = project_root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"backup source must not contain a symlink: {current}")
    source = source.resolve()
    try:
        relative = source.relative_to(project_root)
    except ValueError as error:
        raise ValueError("project backup sources must stay inside project root") from error
    return source, relative


def _is_sqlite_sidecar(path: Path) -> bool:
    name_lower = path.name.lower()
    for suffix in ("-wal", "-shm", "-journal"):
        if name_lower.endswith(suffix):
            base_name = name_lower[: -len(suffix)]
            if any(base_name.endswith(db_ext) for db_ext in DATABASE_SUFFIXES):
                return True
    return False


def _safe_project_files(root: Path, *, exclude_rednote: bool = False) -> list[Path]:
    if not root.exists():
        return []
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"backup source must be a real directory: {root}")
    files: list[Path] = []
    for current_dir, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current_dir)
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if exclude_rednote and dirname in EXCLUDED_ARTIFACT_DIRS:
                continue
            dir_path = current_path / dirname
            if dir_path.is_symlink():
                raise ValueError(f"backup source contains a symlink: {dir_path}")
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs
        for filename in sorted(filenames):
            if exclude_rednote and filename in EXCLUDED_ARTIFACT_DIRS:
                continue
            file_path = current_path / filename
            if file_path.is_symlink():
                raise ValueError(f"backup source contains a symlink: {file_path}")
            if _is_sqlite_sidecar(file_path):
                continue
            if file_path.is_file():
                files.append(file_path)
    return sorted(files)


def _snapshot_file(source: Path, destination: Path) -> bool:
    """Copy a regular file; use SQLite's backup API for database files."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() in DATABASE_SUFFIXES:
        with closing(_connect_readonly(source)) as live, closing(sqlite3.connect(destination)) as snapshot:
            live.backup(snapshot)
            snapshot.execute("PRAGMA journal_mode=DELETE")
            snapshot.commit()
        with closing(_connect_readonly(destination, immutable=True)) as snapshot:
            if (snapshot.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                    or snapshot.execute("PRAGMA foreign_key_check").fetchone() is not None):
                raise ValueError(f"SQLite integrity check failed: {source}")
    else:
        shutil.copyfile(source, destination)
    return source.suffix.lower() in DATABASE_SUFFIXES


def _validate_artifact_references(
    backup_root: Path,
    records: list[dict],
    *,
    allow_missing: bool = False,
) -> list[dict[str, Any]]:
    artifact_names = {
        Path(record["path"]).name
        for record in records
        if record["path"].startswith("artifacts/")
    }
    reference_pattern = re.compile(rb"artifact://artifacts/([A-Za-z0-9_.-]+)")
    warnings_list: list[dict[str, Any]] = []
    for record in records:
        if not record["path"].startswith("runs/"):
            continue
        content = (backup_root / record["path"]).read_bytes()
        missing = {
            match.decode("ascii")
            for match in reference_pattern.findall(content)
            if match.decode("ascii") not in artifact_names
        }
        if missing:
            if not allow_missing:
                raise ValueError(
                    f"run data references missing artifacts: {record['path']}"
                )
            warnings_list.append(
                {
                    "code": "missing_artifact_reference",
                    "path": record["path"],
                    "missing": sorted(missing),
                }
            )
    return warnings_list


def backup_project(
    project_root: Path,
    output_dir: Path,
    *,
    runs_dir: Path = Path("runs"),
    artifacts_dir: Path = Path("artifacts"),
    databases: tuple[Path, ...] = DEFAULT_PROJECT_DATABASES,
    allow_missing_artifacts: bool = False,
) -> dict:
    """Create a project data snapshot in a new directory.

    Stop the web app and worker first. Separate SQLite files are consistent
    individually, but there is no cross-database transaction boundary.
    """
    project_root = Path(project_root).resolve()
    output_dir = Path(output_dir).resolve()
    sources: dict[str, Path] = {}
    snapshot_warnings: list[dict[str, Any]] = []
    selected_databases = list(databases)
    if databases == DEFAULT_PROJECT_DATABASES:
        configured_db = _configured_run_db(project_root)
        if configured_db not in selected_databases:
            candidate = configured_db if configured_db.is_absolute() else project_root / configured_db
            try:
                candidate.resolve().relative_to(project_root)
            except ValueError:
                msg = (
                    f"AGENT_RUN_DB_PATH ({configured_db}) resolves outside project_root "
                    f"({project_root}) and was excluded from project snapshot"
                )
                warnings.warn(msg, UserWarning, stacklevel=2)
                snapshot_warnings.append(
                    {
                        "code": "external_run_db_skipped",
                        "path": str(configured_db),
                        "message": msg,
                    }
                )
            else:
                selected_databases.append(configured_db)

    for configured in (runs_dir, artifacts_dir, *selected_databases):
        source, relative = _relative_source(project_root, Path(configured))
        if source == output_dir or source in output_dir.parents or output_dir in source.parents:
            raise ValueError("backup output must not overlap a backup source")
        if source.is_symlink():
            raise ValueError(f"backup source must not be a symlink: {source}")
        if Path(configured) == Path(runs_dir) and source.is_dir():
            for file in _safe_project_files(source):
                destination = (relative / file.relative_to(source)).as_posix()
                sources[destination] = file
        elif Path(configured) == Path(artifacts_dir) and source.is_dir():
            for file in _safe_project_files(source, exclude_rednote=True):
                destination = (relative / file.relative_to(source)).as_posix()
                sources[destination] = file
        elif source.is_file():
            sources[relative.as_posix()] = source

    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    records: list[dict] = []
    try:
        for relative, source in sorted(sources.items()):
            destination = output_dir / relative
            # SQLite detection is based on the file itself, including DBs under runs/.
            is_sqlite = _snapshot_file(source, destination)
            records.append({
                "path": relative,
                "size_bytes": destination.stat().st_size,
                "sha256": _digest(destination),
                "sqlite": is_sqlite,
            })
        snapshot_warnings.extend(
            _validate_artifact_references(
                output_dir,
                records,
                allow_missing=allow_missing_artifacts,
            )
        )
        manifest: dict[str, Any] = {
            "format": PROJECT_FORMAT,
            "files": records,
            "excluded": [".env", "browser profiles", "model files", "artifacts/rednote-appdata", "artifacts/rednote-browser", "artifacts/rednote-browser.lock"],
        }
        if snapshot_warnings:
            manifest["warnings"] = snapshot_warnings
        (output_dir / PROJECT_MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return manifest
    except BaseException:
        shutil.rmtree(output_dir)
        raise


def verify_project(
    backup_dir: Path,
    *,
    allow_missing_artifacts: bool | None = None,
) -> dict:
    backup_dir = Path(backup_dir)
    if backup_dir.is_symlink() or not backup_dir.is_dir():
        raise ValueError("project backup must be a real directory")
    manifest_path = backup_dir / PROJECT_MANIFEST
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("project backup manifest is missing or unsafe")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or not ({"format", "files", "excluded"} <= set(manifest) <= {"format", "files", "excluded", "warnings"})
    ):
        raise ValueError("invalid project backup manifest")
    if (manifest["format"] != PROJECT_FORMAT or not isinstance(manifest["files"], list)
            or not isinstance(manifest["excluded"], list)
            or ("warnings" in manifest and not isinstance(manifest["warnings"], list))):
        raise ValueError("unsupported project backup format")
    seen: set[str] = set()
    if any(path.is_symlink() for path in backup_dir.rglob("*")):
        raise ValueError("project backup must not contain symlinks")
    for record in manifest["files"]:
        if not isinstance(record, dict) or set(record) != {"path", "size_bytes", "sha256", "sqlite"}:
            raise ValueError("invalid project backup file record")
        relative = record["path"]
        if not isinstance(relative, str) or "\\" in relative:
            raise ValueError("invalid project backup path")
        path = Path(relative)
        if path.is_absolute() or not path.parts or any(
            part in {".", ".."} or ":" in part for part in path.parts
        ):
            raise ValueError("unsafe project backup path")
        normalized = path.as_posix()
        if normalized == PROJECT_MANIFEST or normalized.casefold() in seen:
            raise ValueError("duplicate project backup path")
        seen.add(normalized.casefold())
        cur_check = backup_dir
        for part in Path(normalized).parts:
            cur_check = cur_check / part
            if cur_check.is_symlink():
                raise ValueError("project backup files must not be symlinks")
        target = backup_dir / path
        if target.is_symlink() or not target.is_file():
            raise ValueError("project backup file is missing or unsafe")
        if type(record["size_bytes"]) is not int or record["size_bytes"] < 0 or target.stat().st_size != record["size_bytes"]:
            raise ValueError("project backup size mismatch")
        if not isinstance(record["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None or _digest(target) != record["sha256"]:
            raise ValueError("project backup SHA-256 mismatch")
        if type(record["sqlite"]) is not bool:
            raise ValueError("invalid project backup file type")
        if record["sqlite"]:
            with closing(_connect_readonly(target, immutable=True)) as conn:
                if (conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                        or conn.execute("PRAGMA foreign_key_check").fetchone() is not None):
                    raise ValueError("SQLite integrity check failed")
    actual = {
        path.relative_to(backup_dir).as_posix().casefold()
        for path in backup_dir.rglob("*")
        if path.is_file() and path.relative_to(backup_dir).as_posix() != PROJECT_MANIFEST
    }
    if actual != seen:
        raise ValueError("project backup contains unlisted or missing files")
    allow_missing = (
        allow_missing_artifacts
        if allow_missing_artifacts is not None
        else any(
            isinstance(item, dict) and item.get("code") == "missing_artifact_reference"
            for item in manifest.get("warnings") or []
        )
    )
    _validate_artifact_references(backup_dir, manifest["files"], allow_missing=allow_missing)
    return manifest


def restore_project(
    backup_dir: Path,
    output_dir: Path,
    *,
    allow_missing_artifacts: bool | None = None,
) -> Path:
    backup_dir = Path(backup_dir).resolve()
    output_dir = Path(output_dir).resolve()
    manifest = verify_project(backup_dir, allow_missing_artifacts=allow_missing_artifacts)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    if output_dir == backup_dir or output_dir in backup_dir.parents or backup_dir in output_dir.parents:
        raise ValueError("restore output must not overlap the backup directory")
    output_dir.mkdir(parents=True)
    try:
        for record in manifest["files"]:
            relative = Path(record["path"])
            destination = output_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with (backup_dir / relative).open("rb") as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
        shutil.copyfile(backup_dir / PROJECT_MANIFEST, output_dir / PROJECT_MANIFEST)
        if verify_project(output_dir, allow_missing_artifacts=allow_missing_artifacts) != manifest:
            raise ValueError("restored project snapshot does not match its manifest")
        return output_dir
    except BaseException:
        shutil.rmtree(output_dir)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("backup", help="create an online snapshot in a new directory")
    create.add_argument("--db", type=Path, required=True)
    create.add_argument("--output-dir", type=Path, required=True)
    check = commands.add_parser("verify", help="check SHA-256 and SQLite integrity")
    check.add_argument("--backup-dir", type=Path, required=True)
    recover = commands.add_parser("restore", help="restore into a new directory")
    recover.add_argument("--backup-dir", type=Path, required=True)
    recover.add_argument("--output-dir", type=Path, required=True)
    project = commands.add_parser("backup-project", help="snapshot project data after stopping the app and worker")
    project.add_argument("--project-root", type=Path, default=Path("."))
    project.add_argument("--output-dir", type=Path, required=True)
    project.add_argument("--runs-dir", type=Path, default=Path("runs"))
    project.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    project.add_argument(
        "--run-db", type=Path,
        default=None,
    )
    project.add_argument("--memory-db", type=Path, default=Path("data/memory.db"))
    project.add_argument("--rate-limit-db", type=Path, default=Path("data/external_rate_limits.sqlite3"))
    project.add_argument("--source-status-db", type=Path, default=Path("data/source_status.sqlite3"))
    project.add_argument("--quota-db", type=Path, default=Path("data/external_quotas.sqlite3"))
    project.add_argument("--user-settings", type=Path, default=Path("data/user_settings.json"))
    project.add_argument(
        "--allow-dangling-artifacts",
        action="store_true",
        help="record missing artifact:// references as manifest warnings instead of failing",
    )
    project_check = commands.add_parser("verify-project", help="verify a project data snapshot")
    project_check.add_argument("--backup-dir", type=Path, required=True)
    project_check.add_argument(
        "--allow-dangling-artifacts",
        action="store_true",
        help="allow missing artifact:// references during verification",
    )
    project_restore = commands.add_parser("restore-project", help="restore a project snapshot into a new directory")
    project_restore.add_argument("--backup-dir", type=Path, required=True)
    project_restore.add_argument("--output-dir", type=Path, required=True)
    project_restore.add_argument(
        "--allow-dangling-artifacts",
        action="store_true",
        help="allow missing artifact:// references during restore verification",
    )
    args = parser.parse_args()
    try:
        if args.command == "backup":
            backup(args.db, args.output_dir)
        elif args.command == "verify":
            verify(args.backup_dir)
        elif args.command == "restore":
            restore(args.backup_dir, args.output_dir)
        elif args.command == "backup-project":
            resolved_run_db = args.run_db or _configured_run_db(args.project_root)
            selected = tuple(
                dict.fromkeys(
                    (
                        resolved_run_db,
                        Path("data/run_jobs.db"),
                        args.memory_db,
                        args.rate_limit_db,
                        args.source_status_db,
                        args.quota_db,
                        args.user_settings,
                    )
                )
            )
            external_db_warning = False
            try:
                (resolved_run_db if resolved_run_db.is_absolute() else (args.project_root.resolve() / resolved_run_db)).resolve().relative_to(args.project_root.resolve())
            except ValueError:
                if args.run_db is None:
                    selected = DEFAULT_PROJECT_DATABASES
                    external_db_warning = True
            manifest = backup_project(
                args.project_root, args.output_dir, runs_dir=args.runs_dir,
                artifacts_dir=args.artifacts_dir,
                databases=selected,
                allow_missing_artifacts=args.allow_dangling_artifacts,
            )
            if external_db_warning:
                print(
                    f"warning: AGENT_RUN_DB_PATH ({resolved_run_db}) resolves outside project_root and was skipped",
                    file=sys.stderr,
                )
            for warn in manifest.get("warnings") or []:
                print(f"warning: {warn}", file=sys.stderr)
        elif args.command == "verify-project":
            verify_project(
                args.backup_dir,
                allow_missing_artifacts=True if args.allow_dangling_artifacts else None,
            )
        else:
            restore_project(
                args.backup_dir,
                args.output_dir,
                allow_missing_artifacts=True if args.allow_dangling_artifacts else None,
            )
    except (OSError, ValueError, sqlite3.Error, json.JSONDecodeError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")
    print(f"{args.command} verified")


if __name__ == "__main__":
    main()
