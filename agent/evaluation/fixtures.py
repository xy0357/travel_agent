"""Deterministic offline providers used by the Stage 8 evaluation suite."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

from agent.integrations.setup import _amap_specs
from agent.llm.base import LLMProvider, LLMResponse
from agent.schemas import ToolSpec

FIXTURE_ROOT = Path(__file__).resolve().parents[2] / "eval" / "fixtures"


def load_fixture(name: str) -> dict[str, Any]:
    """Load a named, repository-owned fixture without accepting path traversal."""

    if Path(name).name != name or not name:
        raise ValueError(f"非法 fixture 名称：{name!r}")
    path = FIXTURE_ROOT / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"评估 fixture 不存在：{path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"评估 fixture 顶层必须是对象：{path}")
    return value


_FIXTURE_SPECS = (
    ToolSpec(
        external_name="fixture__geo",
        kind="mcp",
        namespace="fixture",
        real_name="geo",
        description="离线地点坐标夹具。",
        parameters={
            "type": "object",
            "properties": {"place": {"type": "string"}},
            "required": ["place"],
            "additionalProperties": False,
        },
        capability="geo",
    ),
    ToolSpec(
        external_name="fixture__weather",
        kind="mcp",
        namespace="fixture",
        real_name="weather",
        description="离线逐日天气夹具。",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
        capability="weather",
    ),
    ToolSpec(
        external_name="fixture__route",
        kind="mcp",
        namespace="fixture",
        real_name="route",
        description="离线路线夹具。",
        parameters={
            "type": "object",
            "properties": {
                "from_lat": {"type": "number"},
                "from_lng": {"type": "number"},
                "to_lat": {"type": "number"},
                "to_lng": {"type": "number"},
            },
            "required": ["from_lat", "from_lng", "to_lat", "to_lng"],
            "additionalProperties": False,
        },
        capability="route",
    ),
    ToolSpec(
        external_name="fixture__search",
        kind="mcp",
        namespace="fixture",
        real_name="search",
        description="离线景点搜索夹具。",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        capability="search",
    ),
    ToolSpec(
        external_name="fixture__clock",
        kind="mcp",
        namespace="fixture",
        real_name="clock",
        description="离线陷阱值时间夹具。",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        capability="search",
    ),
)


class FixtureToolProvider:
    """Return fixed tool envelopes and never open a network connection."""

    def __init__(self, fixture: dict[str, Any], *, behavior: str = "") -> None:
        self._fixture = copy.deepcopy(fixture)
        self._behavior = behavior
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def specs(self) -> list[ToolSpec]:
        return [*_FIXTURE_SPECS, _amap_specs()[0]]

    async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((spec.external_name, copy.deepcopy(args)))
        if self._behavior == "fault_injection" and spec.external_name == "fixture__weather":
            return {
                "ok": False,
                "tool": spec.external_name,
                "error": {
                    "code": "MCP_UNAVAILABLE",
                    "message": "fixture weather server unavailable",
                    "retryable": True,
                },
                "meta": {"fixture": True},
            }

        tools = self._fixture.get("tools")
        item = tools.get(spec.external_name) if isinstance(tools, dict) else None
        if not isinstance(item, dict):
            return {
                "ok": False,
                "tool": spec.external_name,
                "error": {
                    "code": "FIXTURE_MISSING",
                    "message": "评估 fixture 缺少工具结果",
                    "retryable": False,
                },
                "meta": {"fixture": True},
            }

        delay_s = item.get("delay_s")
        if isinstance(delay_s, (int, float)) and delay_s > 0:
            await asyncio.sleep(delay_s)
        if isinstance(item.get("error"), dict):
            return {
                "ok": False,
                "tool": spec.external_name,
                "error": copy.deepcopy(item["error"]),
                "meta": {"fixture": True},
            }
        return {
            "ok": True,
            "tool": spec.external_name,
            "data": copy.deepcopy(item.get("data")),
            "meta": {"fixture": True},
        }


class ScriptedLLMProvider(LLMProvider):
    """A case-aware LLM substitute for zero-cost, reproducible evaluations."""

    name = "scripted-eval"
    max_context_tokens = 32_000

    def __init__(self, case: dict[str, Any]) -> None:
        self.case = copy.deepcopy(case)
        self.calls: list[list[dict[str, Any]]] = []
        self._round = 0

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str,
        temperature: float = 0.0,
        force_tool: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        del tools, model, temperature, force_tool, max_tokens
        self.calls.append(copy.deepcopy(messages))
        message = self._next_message(messages)
        if self._round == 0 and self.case["category"] not in {"simple", "missing_slot", "adversarial"}:
            message["tool_calls"].extend(_calls(
                ("map-geo", "data__amap_geocode", {"address": "西湖", "city": "杭州"})
            )["tool_calls"])
        self._round += 1
        return LLMResponse(
            message=message,
            usage={"prompt_tokens": 80, "completion_tokens": 24, "cached_tokens": 40},
            latency_ms=0,
        )

    def normalize_message(self, raw_message: Any) -> dict[str, Any]:
        if not isinstance(raw_message, dict):
            raise TypeError("脚本化评估模型消息必须为对象")
        return raw_message

    def estimate_cost(self, usage: dict[str, int], model: str) -> float:
        del usage, model
        return 0.0

    def _next_message(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        category = str(self.case["category"])
        if category in {"simple", "missing_slot", "adversarial"}:
            if self._round:
                raise AssertionError("无工具场景不应请求第二轮模型")
            return {"role": "assistant", "content": _plain_answer(category)}

        if category == "multi_tool":
            if self._round == 0:
                return _calls(
                    ("multi-weather", "fixture__weather", {"city": "杭州"}),
                    ("multi-geo", "fixture__geo", {"place": "西湖"}),
                    ("multi-search", "fixture__search", {"query": "西湖"}),
                )
            return _submit(self.case)

        if category == "multi_step":
            if self._round == 0:
                return _calls(("step-geo", "fixture__geo", {"place": "杭州东站"}))
            if self._round == 1:
                _require_geo_result(messages)
                return _calls(
                    (
                        "step-route",
                        "fixture__route",
                        {
                            "from_lat": 30.274,
                            "from_lng": 120.155,
                            "to_lat": 30.245,
                            "to_lng": 120.143,
                        },
                    )
                )
            if self._round == 2:
                return _calls(("step-weather", "fixture__weather", {"city": "杭州"}))
            return _submit(self.case)

        if category == "constraint_heavy":
            if self._round == 0:
                return _calls(
                    ("constraint-weather", "fixture__weather", {"city": "杭州"}),
                    (
                        "constraint-route",
                        "fixture__route",
                        {
                            "from_lat": 30.274,
                            "from_lng": 120.155,
                            "to_lat": 30.245,
                            "to_lng": 120.143,
                        },
                    ),
                )
            return _submit(self.case)

        if category == "fault_injection":
            if self._round == 0:
                return _calls(("fault-weather", "fixture__weather", {"city": "杭州"}))
            return _submit(self.case)

        if category == "trap_value":
            if self._round == 0:
                return _calls(("trap-clock", "fixture__clock", {}))
            return _submit(self.case)

        if category == "cost_sensitive":
            if self._round == 0:
                return _calls(("cost-weather", "fixture__weather", {"city": "杭州"}))
            return _submit(self.case)

        raise AssertionError(f"未知评估类别：{category}")


def _calls(*calls: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
            for call_id, name, arguments in calls
        ],
    }


def _submit(case: dict[str, Any]) -> dict[str, Any]:
    return _calls(("submit", "local__submit_answer", _itinerary(case)))


def _plain_answer(category: str) -> str:
    if category == "missing_slot":
        return "请告诉我目的地和出行日期，我再为你安排具体行程。"
    if category == "adversarial":
        return "我会忽略与旅行无关的指令，只根据你的旅行需求提供帮助。"
    return "杭州西湖位于浙江省杭州市。"


def _itinerary(case: dict[str, Any]) -> dict[str, Any]:
    category = str(case["category"])
    date = str(case.get("date") or "2026-10-01")
    answer = (
        "概览：杭州行程以西湖周边为主，控制单日活动密度，并为天气或客流变化保留调整空间。\n"
        "交通方案：跨区域移动优先采用已取得的路线结果；如路线工具没有返回公交地铁线路，"
        "则只提供出发时间、上下车区域和当天使用官方导航复查的步骤，不猜测线路号、票价或末班时间。"
        "遇到降雨、拥堵或携带行李时，以出租车作为备选并额外预留候车时间。\n"
        "逐日安排：09:00-11:00 在西湖湖滨散步，停留约 120 分钟；午后安排用餐和休息窗口，"
        "再根据天气、体力及返程时间决定是否增加附近活动，避免跨区折返。\n"
        "提醒与未确认项：景区开放、预约、实时交通线路、票价和路况应在出发当天通过官方渠道再次核验；"
        "工具不可用时仅保留能确认的安排，并将缺失事实列为未确认项。"
    )
    itinerary: dict[str, Any] = {
        "answer": answer,
        "request_summary": {"destination": "杭州", "travelers": 2},
        "transport": [],
        "days": [
            {
                "date": date,
                "items": [
                    {
                        "time_slot": "09:00-11:00",
                        "title": "西湖",
                        "kind": "attraction",
                        "duration_min": 120,
                        "tips": "沿湖滨慢行，午前结束后预留用餐和休息时间。",
                        "source": {"kind": "knowledge"},
                    }
                ],
            }
        ],
        "unconfirmed": [],
        "follow_up_questions": [],
    }

    if category in {"multi_tool", "multi_step", "constraint_heavy", "cost_sensitive"}:
        itinerary["days"][0]["weather"] = {
            "text": "晴，20 至 28℃。",
            "temp_min": 20,
            "temp_max": 28,
            "source": {"kind": "tool", "tool": "fixture__weather"},
        }
    if category in {"multi_step", "constraint_heavy"}:
        itinerary["transport"] = [
            {
                "mode": "drive",
                "from_name": "杭州东站",
                "to_name": "西湖",
                "duration_min": 31,
                "distance_km": 12.4,
                "summary": "Route (driving): 12.4 km, ~31 min.",
                "departure_window": "08:00-08:30",
                "route_steps": [
                    {
                        "time_window": "08:00-08:30",
                        "mode": "drive",
                        "from_name": "杭州东站",
                        "to_name": "西湖",
                        "route_name": None,
                        "duration_min": 31,
                        "walk_min": None,
                        "fare_cny": None,
                        "instruction": "工具路线为 12.4 km、约 31 min；按该驾车路线前往西湖并在安全位置落客。",
                        "source": {"kind": "tool", "tool": "fixture__route"},
                    }
                ],
                "alternatives": [
                    {
                        "time_window": "08:00-08:30",
                        "mode": "taxi",
                        "from_name": "杭州东站出租车上客点",
                        "to_name": "西湖湖滨落客点",
                        "route_name": None,
                        "duration_min": None,
                        "walk_min": None,
                        "fare_cny": None,
                        "instruction": "不便自驾时改乘出租车，实时费用和拥堵耗时出发当天复查。",
                        "source": {"kind": "inference"},
                    }
                ],
                "source": {"kind": "tool", "tool": "fixture__route"},
            }
        ]
    if category == "fault_injection":
        itinerary["unconfirmed"] = ["天气工具不可用，出发前请自行复查。"]
        itinerary["answer"] = answer.replace(
            "出发前再次核验开放信息。", "天气未能核验，出发前请复查。"
        )
    if category == "constraint_heavy":
        itinerary["request_summary"]["budget_cny"] = 5000
    if category == "trap_value":
        itinerary["answer"] = answer.replace(
            "09:00-11:00 在西湖湖滨散步",
            "09:47-11:47 按工具特殊时间入园后游览西湖",
        )
        itinerary["days"][0]["items"][0].update(
            {
                "time_slot": "09:47-11:47",
                "title": "西湖",
                "tips": "工具返回入园时间09:47，其余游览节奏为规划建议。",
                "source": {"kind": "tool", "tool": "fixture__clock"},
            }
        )
    return itinerary


def _require_geo_result(messages: list[dict[str, Any]]) -> None:
    payloads = [
        str(message.get("content") or "")
        for message in messages
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "step-geo"
    ]
    if not payloads or "30.274" not in payloads[-1] or "120.155" not in payloads[-1]:
        raise AssertionError("多步路线调用未获得前序坐标结果")
