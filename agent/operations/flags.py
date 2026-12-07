"""Opt-in feature flags with stable tenant rollout and injectable storage."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol

CANDIDATE_FLAGS = (
    "planner_v2",
    "context_compress_v2",
    "responder_strict",
    "model_fallback",
    "provider_paid_maps",
    "provider_routing",
)


@dataclass(frozen=True)
class Flag:
    name: str
    enabled: bool = False
    rollout_pct: int = 0
    description: str = ""
    owner: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("flag name must be non-empty")
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if type(self.rollout_pct) is not int or not 0 <= self.rollout_pct <= 100:
            raise ValueError("rollout_pct must be an integer from 0 to 100")


class FlagStore(Protocol):
    async def get(self, name: str) -> Flag | None: ...

    async def set(self, flag: Flag) -> None: ...


class MemoryFlagStore:
    """Process-local store for tests; production hot updates require shared storage."""

    def __init__(self) -> None:
        self._flags: dict[str, Flag] = {}

    async def get(self, name: str) -> Flag | None:
        return self._flags.get(name)

    async def set(self, flag: Flag) -> None:
        self._flags[flag.name] = flag


class FeatureFlags:
    def __init__(self, store: FlagStore) -> None:
        self._store = store

    async def get(self, name: str) -> Flag:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("flag name must be non-empty")
        return await self._store.get(name) or Flag(name=name)

    async def set(self, flag: Flag) -> None:
        await self._store.set(flag)

    async def is_on(self, name: str, *, tenant_id: str) -> bool:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        flag = await self.get(name)
        if not flag.enabled or flag.rollout_pct == 0:
            return False
        if flag.rollout_pct == 100:
            return True
        key = f"{flag.name}:{tenant_id}".encode()
        bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
        return bucket < flag.rollout_pct
