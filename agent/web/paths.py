"""运行记录路径解析与目录逃逸防护。"""

from __future__ import annotations

from pathlib import Path

from agent.web.projection import RUN_ID_RE, _valid_id


def _safe_companion_path(path: Path, trace_dir: Path, suffix: str) -> Path | None:
    """Return a trace companion only when its resolved file stays server-owned."""

    candidate = path.with_suffix(suffix)
    try:
        resolved = candidate.resolve()
        if resolved.parent != trace_dir.resolve() or not resolved.is_file():
            return None
    except (OSError, ValueError):
        return None
    return resolved


def _safe_trace_path(trace_dir: Path, reference: str) -> Path:
    """Resolve a client trace reference without permitting path traversal."""

    value = reference.strip().replace("\\", "/")
    if not value or len(value) > 128 or value.startswith("/"):
        raise ValueError("trace reference must be a run id")
    parts = [part for part in value.split("/") if part]
    if len(parts) == 2 and parts[0].lower() == trace_dir.name.lower():
        value = parts[1]
    elif len(parts) != 1:
        raise ValueError("trace reference must be a run id")
    value = value.removesuffix(".jsonl")
    run_id = _valid_id(value)
    if run_id is None:
        raise ValueError("invalid trace reference")
    candidate = (trace_dir / f"{run_id}.jsonl").resolve()
    if candidate.parent != trace_dir.resolve():
        raise ValueError("trace reference is outside the trace directory")
    return candidate


def _public_file_ref(path: Path | None, trace_dir: Path, suffix: str) -> str | None:
    if path is None:
        return None
    try:
        resolved = path.resolve()
        run_id = resolved.name.removesuffix(suffix)
        if (
            resolved.parent != trace_dir.resolve()
            or not RUN_ID_RE.fullmatch(run_id)
            or not resolved.is_file()
        ):
            return None
    except (OSError, ValueError):
        return None
    return f"runs/{run_id}{suffix}"
