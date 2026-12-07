"""Mark expired Stage 6 memories without deleting audit history."""

from agent.memory.store import MemoryStore


def main() -> int:
    store = MemoryStore()
    try:
        count = store.purge_expired()
    finally:
        store.close()
    print(f"已标记 {count} 条过期记忆")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
