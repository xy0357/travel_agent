"""FakeLLM 测试夹具：不访问网络。"""

import json
import os
from pathlib import Path

import pytest

from agent.llm.base import LLMProvider, LLMResponse

USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 0}


class FakeLLM(LLMProvider):
    name = "fake"

    def __init__(self, script: list[tuple[dict, dict]]) -> None:
        self.script = list(script)
        self.calls: list[list[dict]] = []
        self.request_options: list[dict] = []

    async def complete(
        self,
        messages,
        tools=None,
        *,
        model,
        temperature=0.0,
        force_tool=None,
        max_tokens=None,
    ) -> LLMResponse:
        self.calls.append([dict(message) for message in messages])
        self.request_options.append(
            {
                "tools": tools,
                "temperature": temperature,
                "force_tool": force_tool,
                "max_tokens": max_tokens,
            }
        )
        assert self.script, "FakeLLM 脚本已耗尽，可能发生了意外循环"
        message, usage = self.script.pop(0)
        return LLMResponse(message=message, usage=usage or USAGE, latency_ms=1)

    def normalize_message(self, raw_message):
        return raw_message

    def estimate_cost(self, usage, model):
        return 0.0


@pytest.fixture
def fake_llm_factory():
    return FakeLLM


def assistant_text(text: str) -> dict:
    return {"role": "assistant", "content": text}


@pytest.fixture
def sample_itinerary() -> dict:
    return {
        "answer": (
            "概览：两人杭州行程以西湖为核心，按从杭州东站抵达后的顺路动线安排，并保留天气变化时的调整空间。\n"
            "交通方案：建议 08:30 从杭州东站出发，主方案按导航选择道路驾车前往西湖湖滨，"
            "预计约 12 公里；抵达后短距离步行。若道路拥堵，备选为出租车在安全落客点下车，"
            "具体实时耗时和费用需出发当天核验。\n"
            "逐日安排：09:30-11:30 游览西湖，预留 120 分钟；之后根据天气和体力选择湖滨用餐、"
            "休息或缩短步行范围，活动之间保留换乘与排队时间。\n"
            "提醒与未确认项：实时路况、出租车费用、停车或落客位置尚未确认，出发前应使用官方地图复查。"
        ),
        "request_summary": {
            "origin": "杭州东站",
            "destination": "杭州",
            "travelers": 2,
        },
        "transport": [
            {
                "mode": "drive",
                "from_name": "杭州东站",
                "to_name": "西湖",
                "duration_min": 30,
                "distance_km": 12,
                "summary": "杭州东站到西湖驾车约 12 km",
                "departure_window": "08:30-09:00",
                "route_steps": [
                    {
                        "time_window": "08:30-09:00",
                        "mode": "drive",
                        "from_name": "杭州东站",
                        "to_name": "西湖湖滨",
                        "route_name": None,
                        "duration_min": None,
                        "walk_min": None,
                        "fare_cny": None,
                        "instruction": "按出发当天导航选择实时道路，到湖滨安全落客点下车。",
                        "source": {"kind": "inference"},
                    }
                ],
                "alternatives": [
                    {
                        "time_window": "08:30-09:00",
                        "mode": "taxi",
                        "from_name": "杭州东站出租车上客点",
                        "to_name": "西湖湖滨落客点",
                        "route_name": None,
                        "duration_min": None,
                        "walk_min": None,
                        "fare_cny": None,
                        "instruction": "拥堵或携带行李时改乘出租车，费用和耗时出发当天复查。",
                        "source": {"kind": "inference"},
                    }
                ],
                "source": {"kind": "tool", "tool": "osm__routeDistance"},
            }
        ],
        "days": [
            {
                "date": "2026-10-01",
                "weather": {
                    "text": "晴",
                    "temp_min": 20,
                    "temp_max": 30,
                    "source": {"kind": "knowledge"},
                },
                "items": [
                    {
                        "time_slot": "09:30-11:30",
                        "title": "西湖",
                        "duration_min": 120,
                        "tips": "抵达后先沿湖滨慢行，雨势增大时缩短户外路段并就近休息。",
                        "source": {"kind": "knowledge"},
                    }
                ],
            }
        ],
        "unconfirmed": ["实时道路耗时、出租车费用和具体落客位置需出发当天复查。"],
        "follow_up_questions": ["是否需要酒店？", "是否有饮食禁忌？", "是否自驾？"],
    }


def tool_call(call_id: str, name: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        ],
    }


@pytest.fixture(scope="session")
def _test_isolated_data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("ta_data_root")
    (root / "data").mkdir(parents=True, exist_ok=True)
    return root.resolve()


@pytest.fixture(autouse=True)
def _isolate_default_data_stores(
    monkeypatch: pytest.MonkeyPatch,
    _test_isolated_data_root: Path,
) -> None:
    """Keep unisolated SQLite stores out of repo data/ while honoring explicit overrides."""
    from agent.integrations import providers, quota
    from agent.memory import store as memory_store
    from agent.storage import source_status

    orig_status_resolve = source_status._resolve_status_db_path
    orig_quota_root = quota._effective_data_root
    orig_providers_root = providers._effective_data_root
    orig_memory_root = memory_store._effective_data_root

    def _has_explicit_data_root() -> bool:
        return bool(os.environ.get("TRAVEL_AGENT_DATA_ROOT", "").strip())

    def _isolated_status_path() -> Path:
        if _has_explicit_data_root() or source_status.DATA_ROOT != source_status._DEFAULT_DATA_ROOT:
            return orig_status_resolve()
        return (_test_isolated_data_root / "data" / "source_status.sqlite3").resolve()

    def _isolated_quota_root() -> Path:
        if _has_explicit_data_root() or quota.DATA_ROOT != quota._DEFAULT_DATA_ROOT:
            return orig_quota_root()
        return _test_isolated_data_root

    def _isolated_providers_root() -> Path:
        if _has_explicit_data_root() or providers.DATA_ROOT != providers._DEFAULT_DATA_ROOT:
            return orig_providers_root()
        return _test_isolated_data_root

    def _isolated_memory_root() -> Path:
        if _has_explicit_data_root() or memory_store.DATA_ROOT != memory_store._DEFAULT_DATA_ROOT:
            return orig_memory_root()
        return _test_isolated_data_root

    monkeypatch.setattr(source_status, "_resolve_status_db_path", _isolated_status_path)
    monkeypatch.setattr(quota, "_effective_data_root", _isolated_quota_root)
    monkeypatch.setattr(providers, "_effective_data_root", _isolated_providers_root)
    monkeypatch.setattr(memory_store, "_effective_data_root", _isolated_memory_root)


@pytest.fixture
def isolated_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = (tmp_path / "isolated_data_root").resolve()
    (root / "data").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(root))
    return root
