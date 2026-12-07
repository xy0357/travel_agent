"""JSONL execution trace with credential masking and replay support."""

import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from agent.paths import data_root, is_frozen, runs_dir
from agent.security import redact_sensitive, redact_value


def mask(text: str) -> str:
    return redact_sensitive(text).replace("[REDACTED:credential]", "***")


def append_event(trace_file: str | Path, run_id: str, event_name: str, **fields) -> None:
    """Append an event after the owning Trace handle has been closed."""

    record = {
        "ts": datetime.now(UTC).astimezone().isoformat(timespec="milliseconds"),
        "event": event_name,
        "run_id": run_id,
    }
    record.update(fields)
    line = mask(json.dumps(record, ensure_ascii=False, default=str)) + "\n"
    with Path(trace_file).open("a", encoding="utf-8") as handle:
        handle.write(line)


class Trace:
    def __init__(self, run_id: str | None = None, trace_dir: str = "runs") -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        if trace_dir is None or str(trace_dir) == "runs":
            self.dir = runs_dir().resolve()
        else:
            candidate = Path(trace_dir).expanduser()
            if not candidate.is_absolute() and is_frozen():
                candidate = data_root() / candidate
            self.dir = candidate.resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{self.run_id}.jsonl"
        self._fh = self.path.open("a", encoding="utf-8")

    def event(self, event_name: str, **fields) -> None:
        record = {
            "ts": datetime.now(UTC).astimezone().isoformat(timespec="milliseconds"),
            "event": event_name,
            "run_id": self.run_id,
        }
        record.update(fields)
        self._fh.write(mask(json.dumps(record, ensure_ascii=False, default=str)) + "\n")
        self._fh.flush()

    @staticmethod
    def _atomic_write_text(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(text, encoding="utf-8")
            for attempt in range(5):
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.01 * (2**attempt))
        finally:
            tmp.unlink(missing_ok=True)

    def save_messages(self, messages: list[dict]) -> str:
        path = self.dir / f"{self.run_id}.messages.json"
        self._atomic_write_text(
            path,
            mask(json.dumps(messages, ensure_ascii=False, indent=2, default=str)),
        )
        return str(path)

    def save_itinerary(self, itinerary: dict) -> str:
        """保存经校验的结构化行程，并沿用运行记录的脱敏规则。"""

        path = self.dir / f"{self.run_id}.itinerary.json"
        self._atomic_write_text(
            path,
            mask(json.dumps(itinerary, ensure_ascii=False, indent=2, default=str)),
        )
        return str(path)

    def close(self) -> None:
        try:
            self._fh.close()
        except OSError:
            return


def replay(trace_file: str) -> list[dict]:
    return [
        redact_value(json.loads(line))
        for line in Path(trace_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
