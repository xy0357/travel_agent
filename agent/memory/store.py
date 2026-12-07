"""SQLite-backed L1/L2 memory storage."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agent.config import DATA_ROOT, settings
from agent.paths import data_root, resolve_data_path
from agent.runtime.trace import mask
from agent.security import redact_value

_DEFAULT_DATA_ROOT = DATA_ROOT
_DEFAULT_MEMORY_DB_SETTING = str((_DEFAULT_DATA_ROOT / "data" / "memory.db").resolve())


def _effective_data_root() -> Path:
    return DATA_ROOT if DATA_ROOT != _DEFAULT_DATA_ROOT else data_root()

MAX_ACTIVE_FACTS = 499
MAX_TTL_DAYS = 3650
USER_AUTHORED_SOURCES = frozenset({"user_stated", "user_manual"})
_RETRY_DELAYS_S = (0.02, 0.04, 0.08, 0.16, 0.32)
_TRANSIENT_BEGIN_ERRORS = ("readonly database", "database is locked")
_SEAT_TOKENS = ("靠窗", "过道", "座位", "二等座", "一等座", "商务座")
_FACT_POLARITY_PREFIX_RE = re.compile(
    r"^(?:用户)?(?:平时|一直|通常|一般|经常|总是|比较|很|非常|稍微|有点|不太?|并非|不|"
    r"喜欢|不喜欢|爱吃|不爱吃|不吃|吃|爱喝|不喝|喝|偏爱|偏好|不偏好|"
    r"想|不想|要|不要|不用|无需|避免|拒绝|讨厌|习惯|接受|不接受|倾向(?:于)?|"
    r"住|不住|去|不去|看|不看|逛|不逛|爬|不爬|带|不带|有|没有|需要|不需要)+"
)


def normalize_ttl_days(value: Any) -> int | None:
    """Validate and clamp fact retention days, rejecting non-positive or overflowing values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        days = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if days <= 0:
        return None
    return min(days, MAX_TTL_DAYS)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    summary     TEXT,
    turn_count  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    msg_id      TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    payload     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    UNIQUE(session_id, seq),
    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, seq);
CREATE TABLE IF NOT EXISTS memories (
    memory_id   TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    subject     TEXT NOT NULL,
    category    TEXT NOT NULL,
    content     TEXT NOT NULL,
    raw_text    TEXT,
    source      TEXT NOT NULL,
    confidence  REAL NOT NULL,
    evidence    TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    expires_at  TEXT,
    status      TEXT NOT NULL DEFAULT 'active',
    hit_count   INTEGER NOT NULL DEFAULT 0,
    last_hit_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_mem_user_cat
    ON memories(user_id, category, status);
CREATE INDEX IF NOT EXISTS idx_mem_expire ON memories(expires_at);
CREATE TABLE IF NOT EXISTS episodes (
    episode_id  TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    city        TEXT,
    summary     TEXT NOT NULL,
    artifact_ref TEXT
);
"""


@dataclass(frozen=True)
class MemoryItem:
    memory_id: str
    content: str
    category: str
    source: str
    confidence: float
    evidence: str | None
    expires_at: str | None
    updated_at: str

    def to_public(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "category": self.category,
            "source": self.source,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "expires_at": self.expires_at,
        }


def _now() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _like_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _constraint_numbers(value: str) -> set[str]:
    return {number.replace(",", "") for number in re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", value)}


def _constraint_topic(value: str) -> str | None:
    topics = {
        "budget": ("预算", "花费", "费用", "元"),
        "travelers": ("人数", "旅客", "同行", "人"),
        "duration": ("天数", "时长", "几天", "天"),
        "date": ("日期", "出发日", "返程日", "年", "月", "日"),
    }
    return next(
        (topic for topic, markers in topics.items() if any(marker in value for marker in markers)),
        None,
    )


def _fact_stem(value: str) -> str:
    stripped = _FACT_POLARITY_PREFIX_RE.sub("", value.strip())
    return re.sub(r"[\W_]+", "", stripped, flags=re.UNICODE).casefold()


def _conflicts_with_inferred(category: str, stated_content: str, inferred_content: str) -> bool:
    norm_stated = re.sub(r"[\W_]+", "", stated_content, flags=re.UNICODE).casefold()
    norm_inferred = re.sub(r"[\W_]+", "", inferred_content, flags=re.UNICODE).casefold()
    if norm_stated and norm_stated == norm_inferred:
        return True
    if category == "constraint":
        stated_topic = _constraint_topic(stated_content)
        if stated_topic is not None and stated_topic == _constraint_topic(inferred_content):
            return True
    if any(tok in stated_content for tok in _SEAT_TOKENS) and any(
        tok in inferred_content for tok in _SEAT_TOKENS
    ):
        return True
    s1 = _fact_stem(stated_content)
    s2 = _fact_stem(inferred_content)
    if not s1 or not s2:
        return False
    if s1 == s2:
        return True
    return len(s1) >= 2 and len(s2) >= 2 and (s1 in s2 or s2 in s1)


class MemoryStore:
    """Owns one SQLite connection and the Stage 6 memory invariants."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        effective = _effective_data_root()
        if db_path is not None:
            self.path = resolve_data_path(
                db_path,
                default_relative=Path("data") / "memory.db",
                effective_root=effective,
            )
        else:
            self.path = resolve_data_path(
                settings.memory_db_path,
                default_relative=Path("data") / "memory.db",
                default_setting=_DEFAULT_MEMORY_DB_SETTING,
                effective_root=effective,
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        try:
            with self._lock:
                self.conn.execute("PRAGMA foreign_keys=ON")
                self.conn.execute("PRAGMA busy_timeout=5000")
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.executescript(SCHEMA)
                self.conn.commit()
        except BaseException:
            self.conn.close()
            raise

    def _begin_immediate_locked(self) -> None:
        attempt = 0
        while True:
            try:
                self.conn.execute("BEGIN IMMEDIATE")
                return
            except sqlite3.OperationalError as error:
                message = str(error).casefold()
                if attempt >= len(_RETRY_DELAYS_S) or not any(
                    token in message for token in _TRANSIENT_BEGIN_ERRORS
                ):
                    raise
                time.sleep(_RETRY_DELAYS_S[attempt])
                attempt += 1

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Serialize SQLite write transactions with BEGIN IMMEDIATE and rollback."""
        with self._lock:
            self._begin_immediate_locked()
            try:
                yield self.conn
                self.conn.commit()
            except BaseException:
                self.conn.rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def ensure_session(self, session_id: str, user_id: str) -> None:
        with self._write_tx():
            existing = self.conn.execute(
                "SELECT user_id FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if existing and existing["user_id"] != user_id:
                raise ValueError("session_id 已属于其他用户")
            self.conn.execute(
                "INSERT OR IGNORE INTO sessions(session_id,user_id,started_at) "
                "VALUES(?,?,?)",
                (session_id, user_id, _now()),
            )

    def save_messages(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        *,
        batch_id: str | None = None,
    ) -> int:
        """Append one run atomically; retrying the same batch writes nothing."""

        if not messages:
            return 0
        payloads = [mask(_json(message)) for message in messages]
        batch = batch_id or hashlib.sha256("\n".join(payloads).encode()).hexdigest()
        inserted = 0
        now = _now()
        with self._write_tx():
            base = int(
                self.conn.execute(
                    "SELECT COALESCE(MAX(seq),0) AS value FROM messages WHERE session_id=?",
                    (session_id,),
                ).fetchone()["value"]
            )
            for index, payload in enumerate(payloads, start=1):
                msg_id = hashlib.sha256(
                    f"{session_id}:{batch}:{index}".encode()
                ).hexdigest()
                cursor = self.conn.execute(
                    "INSERT OR IGNORE INTO messages"
                    "(msg_id,session_id,seq,payload,created_at) VALUES(?,?,?,?,?)",
                    (msg_id, session_id, base + index, payload, now),
                )
                inserted += cursor.rowcount
            if inserted:
                self.conn.execute(
                    "UPDATE sessions SET turn_count=turn_count+1 WHERE session_id=?",
                    (session_id,),
                )
        return inserted

    def load_messages(self, session_id: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT payload FROM messages WHERE session_id=? "
                "ORDER BY seq DESC LIMIT ?",
                (session_id, max(1, limit)),
            ).fetchall()
        return [json.loads(row["payload"]) for row in reversed(rows)]

    def get_summary(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT summary FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
        return json.loads(row["summary"]) if row and row["summary"] else None

    def set_summary(self, session_id: str, summary: dict[str, Any]) -> None:
        with self._write_tx():
            self.conn.execute(
                "UPDATE sessions SET summary=? WHERE session_id=?",
                (_json(redact_value(summary)), session_id),
            )

    def write_facts(
        self,
        user_id: str,
        facts: list[dict[str, Any]],
        *,
        session_id: str = "",
    ) -> int:
        inserted = 0
        with self._write_tx():
            self._expire_active_locked(user_id)
            for fact in facts:
                fact = redact_value(fact)
                content = str(fact.get("content") or "").strip()
                if not content:
                    continue
                category = str(fact.get("category") or "preference")
                source = str(fact.get("source") or "inferred")
                is_user_authored = source in USER_AUTHORED_SOURCES
                confidence = float(
                    fact.get(
                        "confidence", 1.0 if is_user_authored else 0.5
                    )
                )
                confidence = 1.0 if is_user_authored else min(confidence, 0.7)
                ttl_days = normalize_ttl_days(fact.get("ttl_days"))
                expires_at = None
                if ttl_days is not None:
                    expires_at = (
                        datetime.now(UTC) + timedelta(days=ttl_days)
                    ).astimezone().isoformat(timespec="seconds")

                duplicate = self.conn.execute(
                    "SELECT memory_id,source FROM memories "
                    "WHERE user_id=? AND category=? AND content=? AND status='active'",
                    (user_id, category, content),
                ).fetchone()
                if duplicate:
                    if is_user_authored or duplicate["source"] not in USER_AUTHORED_SOURCES:
                        self.conn.execute(
                            "UPDATE memories SET source=?,confidence=?,raw_text=?,"
                            "evidence=?,expires_at=?,updated_at=? WHERE memory_id=?",
                            (
                                source,
                                confidence,
                                fact.get("raw_text"),
                                fact.get("evidence") or session_id or None,
                                expires_at,
                                _now(),
                                duplicate["memory_id"],
                            ),
                        )
                    continue

                if source == "inferred" and self._matches_stated_constraint(
                    user_id, category, content
                ):
                    continue

                if is_user_authored:
                    inferred_rows = self.conn.execute(
                        "SELECT memory_id, content FROM memories "
                        "WHERE user_id=? AND category=? AND source='inferred' AND status='active'",
                        (user_id, category),
                    ).fetchall()
                    superseded_ids = [
                        row["memory_id"]
                        for row in inferred_rows
                        if _conflicts_with_inferred(category, content, str(row["content"] or ""))
                    ]
                    if superseded_ids:
                        now_ts = _now()
                        self.conn.executemany(
                            "UPDATE memories SET status='superseded',updated_at=? WHERE memory_id=?",
                            [(now_ts, mid) for mid in superseded_ids],
                        )
                if not self._make_room(user_id):
                    continue
                now = _now()
                self.conn.execute(
                    "INSERT INTO memories(memory_id,user_id,subject,category,content,"
                    "raw_text,source,confidence,evidence,created_at,updated_at,expires_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        uuid.uuid4().hex,
                        user_id,
                        str(fact.get("subject") or user_id),
                        category,
                        content,
                        fact.get("raw_text"),
                        source,
                        confidence,
                        fact.get("evidence") or session_id or None,
                        now,
                        now,
                        expires_at,
                    ),
                )
                inserted += 1
        return inserted

    def _matches_stated_constraint(
        self, user_id: str, category: str, content: str
    ) -> bool:
        """Suppress only numeric-equivalent inferred constraints."""

        if category != "constraint":
            return False
        numbers = _constraint_numbers(content)
        topic = _constraint_topic(content)
        if not numbers or topic is None:
            return False
        with self._lock:
            rows = self.conn.execute(
                "SELECT content FROM memories WHERE user_id=? AND category=? "
                "AND source IN ('user_stated','user_manual') AND status='active'",
                (user_id, category),
            ).fetchall()
        return any(
            topic == _constraint_topic(row["content"])
            and bool(numbers & _constraint_numbers(row["content"]))
            for row in rows
        )

    def _expire_active_locked(self, user_id: str | None = None) -> int:
        now = _now()
        if user_id is not None:
            cursor = self.conn.execute(
                "UPDATE memories SET status='expired',updated_at=? "
                "WHERE user_id=? AND status='active' AND expires_at IS NOT NULL "
                "AND julianday(expires_at)<=julianday(?)",
                (now, user_id, now),
            )
        else:
            cursor = self.conn.execute(
                "UPDATE memories SET status='expired',updated_at=? "
                "WHERE status='active' AND expires_at IS NOT NULL "
                "AND julianday(expires_at)<=julianday(?)",
                (now, now),
            )
        return cursor.rowcount

    def _make_room(self, user_id: str) -> bool:
        with self._lock:
            self._expire_active_locked(user_id)
            count = int(
                self.conn.execute(
                    "SELECT COUNT(*) AS value FROM memories "
                    "WHERE user_id=? AND status='active'",
                    (user_id,),
                ).fetchone()["value"]
            )
            if count < MAX_ACTIVE_FACTS:
                return True
            row = self.conn.execute(
                "SELECT memory_id FROM memories WHERE user_id=? AND status='active' "
                "AND source NOT IN ('user_stated','user_manual') ORDER BY confidence,updated_at LIMIT 1",
                (user_id,),
            ).fetchone()
            if row is None:
                return False
            self.conn.execute(
                "UPDATE memories SET status='superseded',updated_at=? WHERE memory_id=?",
                (_now(), row["memory_id"]),
            )
            return True

    def search(
        self,
        user_id: str,
        category: str | None = None,
        *,
        limit: int = 8,
        record_hit: bool = False,
    ) -> list[MemoryItem]:
        sql = (
            "SELECT * FROM memories WHERE user_id=? AND status='active' "
            "AND (expires_at IS NULL OR julianday(expires_at)>julianday(?))"
        )
        args: list[Any] = [user_id, _now()]
        if category:
            sql += " AND category=?"
            args.append(category)
        sql += " ORDER BY confidence DESC,updated_at DESC LIMIT ?"
        args.append(max(1, limit))
        with self._lock:
            rows = self.conn.execute(sql, args).fetchall()
        if record_hit and rows:
            now = _now()
            with self._write_tx() as conn:
                conn.executemany(
                    "UPDATE memories SET hit_count=hit_count+1,last_hit_at=? "
                    "WHERE memory_id=?",
                    [(now, row["memory_id"]) for row in rows],
                )
        return [
            MemoryItem(
                memory_id=row["memory_id"],
                content=row["content"],
                category=row["category"],
                source=row["source"],
                confidence=float(row["confidence"]),
                evidence=row["evidence"],
                expires_at=row["expires_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def forget(self, user_id: str, keyword: str) -> int:
        pattern = f"%{_like_literal(keyword)}%"
        with self._write_tx():
            cursor = self.conn.execute(
                "UPDATE memories SET status='deleted',updated_at=? "
                "WHERE user_id=? AND status='active' "
                "AND (content LIKE ? ESCAPE '\\' OR raw_text LIKE ? ESCAPE '\\')",
                (_now(), user_id, pattern, pattern),
            )
            return cursor.rowcount

    def list_active(self, user_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM memories WHERE user_id=? AND status='active' "
                "AND (expires_at IS NULL OR julianday(expires_at)>julianday(?)) "
                "ORDER BY updated_at DESC, confidence DESC LIMIT ?",
                (user_id, _now(), max(1, min(limit, 200))),
            ).fetchall()
        return [
            {
                "memory_id": row["memory_id"],
                "content": row["content"],
                "category": row["category"],
                "source": row["source"],
                "confidence": float(row["confidence"]),
                "updated_at": row["updated_at"],
                "expires_at": row["expires_at"],
            }
            for row in rows
        ]

    def add_manual(
        self,
        user_id: str,
        content: str,
        *,
        category: str = "preference",
        ttl_days: int = 365,
    ) -> dict[str, Any]:
        cleaned = mask(str(content or "").strip())
        if not cleaned or len(cleaned) > 200:
            raise ValueError("记忆内容长度需在 1 到 200 字符之间")
        allowed_cats = {"preference", "constraint", "profile", "habit"}
        norm_cat = category if category in allowed_cats else "preference"
        now = _now()
        days = normalize_ttl_days(ttl_days) or 1
        expires_at = (datetime.now(UTC) + timedelta(days=days)).isoformat(timespec="seconds")
        digest = hashlib.sha256(f"{norm_cat}:{cleaned.casefold()}".encode()).hexdigest()[:16]
        with self._write_tx():
            self._expire_active_locked(user_id)
            row = self.conn.execute(
                "SELECT memory_id FROM memories WHERE user_id=? AND category=? AND status='active' "
                "AND (subject=? OR LOWER(content)=?)",
                (user_id, norm_cat, digest, cleaned.casefold()),
            ).fetchone()
            if row is not None:
                memory_id = str(row["memory_id"])
                self.conn.execute(
                    "UPDATE memories SET content=?,raw_text=?,source='user_manual',confidence=1.0,updated_at=?,expires_at=? WHERE memory_id=?",
                    (cleaned, cleaned, now, expires_at, memory_id),
                )
            else:
                if not self._make_room(user_id):
                    raise ValueError("用户记忆已达上限，请先删除部分记忆后再添加")
                memory_id = uuid.uuid4().hex
                self.conn.execute(
                    "INSERT INTO memories(memory_id,user_id,subject,category,content,raw_text,"
                    "source,confidence,evidence,created_at,updated_at,expires_at,status) "
                    "VALUES(?,?,?,?,?,?,?,1.0,NULL,?,?,?,'active')",
                    (memory_id, user_id, digest, norm_cat, cleaned, cleaned, "user_manual", now, now, expires_at),
                )
        return {
            "memory_id": memory_id,
            "content": cleaned,
            "category": norm_cat,
            "source": "user_manual",
            "confidence": 1.0,
            "updated_at": now,
            "expires_at": expires_at,
        }

    def delete_by_id(self, user_id: str, memory_id: str) -> bool:
        with self._write_tx():
            cursor = self.conn.execute(
                "UPDATE memories SET status='deleted',updated_at=? "
                "WHERE user_id=? AND memory_id=? AND status='active'",
                (_now(), user_id, memory_id),
            )
            return cursor.rowcount > 0

    def purge_expired(self) -> int:
        with self._write_tx():
            return self._expire_active_locked()

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        """List session summaries for one owner under the store lock."""
        with self._lock:
            cols = {
                str(col_row[1])
                for col_row in self.conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            has_summary = "summary" in cols
            select_sql = (
                "SELECT session_id,user_id,started_at,ended_at,turn_count"
                + (",summary" if has_summary else "")
                + " FROM sessions WHERE user_id=? ORDER BY started_at DESC"
            )
            rows = self.conn.execute(select_sql, (user_id,)).fetchall()
            return [dict(row) for row in rows]

    def add_episode(
        self,
        user_id: str,
        session_id: str,
        summary: str,
        *,
        city: str | None = None,
        artifact_ref: str | None = None,
    ) -> str:
        episode_id = uuid.uuid4().hex
        with self._write_tx():
            self.conn.execute(
                "INSERT INTO episodes(episode_id,user_id,session_id,occurred_at,city,"
                "summary,artifact_ref) VALUES(?,?,?,?,?,?,?)",
                (episode_id, user_id, session_id, _now(), mask(city) if city else city,
                 mask(summary), mask(artifact_ref) if artifact_ref else artifact_ref),
            )
        return episode_id
