"""Ollama native chat adapter with bounded context and no cloud fallback."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from copy import deepcopy
from datetime import date, timedelta
from typing import Any, ClassVar
from uuid import uuid4

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError

from agent.config import settings
from agent.errors import BudgetExceededError
from agent.llm.base import AnswerPhase, LLMProvider, LLMResponse, answer_snapshot
from agent.llm.runtime import (
    before_model_request,
    record_attempt,
    remaining_seconds,
    remaining_token_budget,
)
from agent.prompting.compaction import collapse_old_turns, compact_tool_results
from agent.prompting.metrics import estimate_tokens
from agent.security import (
    is_local_model_url,
    make_pinned_async_transport,
    redact_sensitive,
    redact_value,
)

_REAL_HTTPX_HANDLE_ASYNC_REQUEST = httpx.AsyncHTTPTransport.handle_async_request

_TIME_RANGE_PATTERN = "^([01][0-9]|2[0-3]):[0-5][0-9]-([01][0-9]|2[0-3]):[0-5][0-9]$"


class OllamaOutputError(ValueError):
    """Safe, actionable output failures without exposing upstream response text."""

    MESSAGES: ClassVar[dict[str, str]] = {
        "MODEL_OUTPUT_LIMIT": "本地模型输出达到长度上限，行程详情未生成完整。请减少行程天数或拆分规划后重试。",
        "MODEL_STREAM_INCOMPLETE": "本地模型响应提前结束，未收到完成标记。请检查 Ollama 服务后重试。",
        "MODEL_OUTPUT_INVALID": "本地模型返回的行程格式不完整，无法校验。请重试原需求。",
        "MODEL_CONTEXT_LIMIT": "本次资料超过本地模型上下文容量，已停止请求。请拆分需求或减少查询范围。",
        "MODEL_TOOL_PARSE_FAILED": "本地模型工具调用格式解析失败，单次恢复未成功。请检查 Ollama 后重试原需求。",
        "MODEL_THINKING_LOOP": "本地模型推理过长或陷入重复思考，已中止并切换直接生成。",
        "MODEL_UPSTREAM_ERROR": "Ollama 生成失败，请检查本地服务日志。",
    }

    def __init__(self, code: str, *, usage: dict[str, int] | None = None) -> None:
        self.code = code
        self.usage = dict(usage or {})
        self.public_message = self.MESSAGES[code]
        super().__init__(self.public_message)


def _detect_thinking_stall(
    thinking: str,
    *,
    elapsed_s: float,
    repairing: bool,
    max_chars: int | None = None,
    max_s: float | None = None,
) -> str | None:
    """Detect runaway or repetitive local thinking bursts before they exhaust timeouts."""
    eff_max_chars = max_chars if max_chars is not None else (3600 if repairing else 7500)
    eff_max_s = max_s if max_s is not None else (35.0 if repairing else 75.0)
    if elapsed_s >= eff_max_s and len(thinking) >= 200:
        return "thinking_time_limit"
    if len(thinking) >= eff_max_chars:
        return "thinking_char_limit"
    if len(thinking) >= 1600:
        tail = thinking[-2400:]
        clauses = [
            re.sub(r"\s+", " ", part).strip().lower()
            for part in re.split(r"[\n。！？；;]+|(?<=\.)\s+", tail)
        ]
        clauses = [c for c in clauses if len(c) >= 24]
        if clauses:
            counts: dict[str, int] = {}
            for clause in clauses:
                counts[clause] = counts.get(clause, 0) + 1
                if counts[clause] >= 3:
                    return "thinking_loop"
            if len(clauses) >= 10 and (len(counts) / len(clauses)) < 0.55:
                return "thinking_loop"
    return None


def _response_excerpt(response: httpx.Response | None, limit: int = 800) -> str | None:
    """Keep a redacted provider message for the local trace only."""
    if response is None:
        return None
    try:
        text = response.text
    except Exception:  # noqa: BLE001 - diagnostics must never mask the real error
        return None
    text = redact_sensitive(" ".join((text or "").split()))
    return text[:limit] or None


def _is_tool_parse_error(body: bytes) -> bool:
    text = body.decode("utf-8", errors="replace")
    try:
        envelope = json.loads(text)
    except (ValueError, TypeError):
        envelope = None
    if isinstance(envelope, dict) and isinstance(envelope.get("error"), str):
        text = envelope["error"]
    lowered = text.casefold()
    return bool(
        "tool" in lowered and ("pars" in lowered or "xml" in lowered)
        or "xml syntax error" in lowered
        and re.search(r"</?(?:function|parameter)(?:\s|>)", lowered)
    )


def _local_tool_schemas(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ollama does not need strict-mode padding for optional source metadata."""
    result = deepcopy(tools)

    def relax(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                relax(item)
        elif isinstance(node, dict):
            properties = node.get("properties") or {}
            optional = {"confidence", "retrieved_at", "note", "geo", "alerts", "distance_km", "route_name", "walk_min"}
            if properties and "required" in node:
                node["required"] = [name for name in node["required"] if name not in optional]
            if {"kind", "tool"} <= properties.keys():
                for name in ("confidence", "retrieved_at", "note"):
                    properties.pop(name, None)
            for value in node.values():
                relax(value)

    for tool in result:
        if tool.get("function", {}).get("name") in {"local__submit_answer", "local__validate_itinerary"}:
            relax(tool["function"]["parameters"])
    return result


def _reconcile_budget(arguments: dict[str, Any]) -> None:
    estimate = arguments.get("budget_estimate")
    if not isinstance(estimate, dict) or not isinstance(estimate.get("breakdown"), list):
        return
    amounts = [line.get("amount_cny") if isinstance(line, dict) else None for line in estimate["breakdown"]]
    if not amounts or not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 for value in amounts):
        return
    total = round(sum(amounts), 2)
    if estimate.get("total_cny") != total:
        estimate["total_cny"] = total
        arguments["answer"] = str(arguments.get("answer") or "") + f"\n费用核算：上述分项参考开销合计为 {total:g} 元；未核验单价仍为估算。"


def _drop_sight_plan(arguments: dict[str, Any]) -> None:
    """The plan guides generation; only the single ordered timeline is submitted."""
    days = arguments.get("days")
    if isinstance(days, list):
        for day in days:
            if isinstance(day, dict):
                day.pop("sights", None)


class OllamaProvider(LLMProvider):
    name = "ollama"

    @staticmethod
    def prepare_itinerary(payload: dict[str, Any]) -> dict[str, Any]:
        from agent.itinerary.rendering import prepare_local_itinerary

        return prepare_local_itinerary(payload)

    def __init__(
        self, base_url: str = "http://127.0.0.1:11434", *,
        timeout_s: float = 180.0, context_tokens: int = 16_384,
        max_output_tokens: int = 8_192, adaptive_output_tokens: bool = False,
    ) -> None:
        self.max_context_tokens = context_tokens
        self._max_output_tokens = max_output_tokens
        # 开启后按「上下文剩余量」动态给输出预算：输入小就多给，输入大就少给，
        # 避免固定预算在小输入时浪费、在大输入时挤掉正文。
        self._adaptive_output_tokens = adaptive_output_tokens
        self._timeout_s = timeout_s
        self._local_privacy = is_local_model_url(base_url)
        client_kwargs: dict[str, Any] = {
            "base_url": base_url.rstrip("/") + "/",
            "trust_env": False,
            "follow_redirects": False,
            "timeout": timeout_s,
        }
        if not self._local_privacy:
            client_kwargs["transport"] = make_pinned_async_transport(
                httpx.AsyncHTTPTransport,
                real_base_handler=_REAL_HTTPX_HANDLE_ASYNC_REQUEST,
            )
        self._client = httpx.AsyncClient(**client_kwargs)

    def prepare_context_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prepared = _local_tool_schemas(tools)
        for tool in prepared:
            if tool.get("function", {}).get("name") == "local__submit_answer":
                tool["function"]["parameters"] = {"type": "object", "properties": {}, "required": []}
                tool["function"]["description"] = "信息已收集完成时调用，参数留空；系统将接着生成完整结构化行程并执行原有校验。"
        return prepared

    def _payload(self, messages, tools, model, temperature, force_tool, max_tokens):
        history = deepcopy(messages)
        for message in history:
            for call in message.get("tool_calls") or []:
                args = call["function"].get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                    except (ValueError, TypeError):
                        parsed = {}
                    call["function"]["arguments"] = parsed if isinstance(parsed, dict) else {}
        selected = tools
        if not force_tool and tools and any(tool.get("function", {}).get("name") == "local__submit_answer" for tool in tools):
            successful: dict[str, int] = {}
            for message in history:
                if message.get("role") != "tool":
                    continue
                try:
                    envelope = json.loads(message.get("content") or "{}")
                except (ValueError, TypeError):
                    continue
                if isinstance(envelope, dict) and envelope.get("ok"):
                    name = envelope.get("tool", "")
                    successful[name] = successful.get(name, 0) + 1
            capped = {name for name in ("local__calculate", "local__date_math") if successful.get(name, 0) >= 2}
            if successful.get("data__amap_geocode", 0) >= 6:
                capped.add("data__amap_geocode")
            if capped:
                selected = [tool for tool in tools if tool.get("function", {}).get("name") not in capped]
                history.append({"role": "user", "content": (
                    "本次辅助查询已达到上限，停止累计或重复查询。继续完成尚未核验的天气、路线，或依据已有结果提交方案，"
                    "预算分项合计必须相符；如无法满足预算，应如实说明并提供调整建议。"
                )})
        if force_tool:
            selected = [tool for tool in tools or [] if tool["function"]["name"] == force_tool]
            if not selected:
                raise ValueError("force_tool 指定的工具不在 tools 中")
            history.append({"role": "user", "content": (
                f"本轮只调用 {force_tool} 提交结果，不要用普通文本作答。"
                "依据已有工具结果填写，未确认信息必须如实披露。"
            )})
        payload = {
            "model": model, "messages": history, "think": False, "stream": True,
            "keep_alive": "10m", "options": {
                "num_ctx": self.max_context_tokens,
                "num_predict": min(max_tokens or self._max_output_tokens, self._max_output_tokens),
                "temperature": temperature,
            },
        }
        if selected:
            payload["tools"] = self.prepare_context_tools(selected)
        if any(tool.get("function", {}).get("name") == "local__submit_answer" for tool in selected or []):
            history.append({"role": "user", "content": (
                "执行提示：只调用已提供的工具。没有 artifact 引用时不要调用 read_artifact；"
                "失败的同一调用不要重复。取数完成就提交结果；优先用 revise_answer 修正失败字段。"
                "遵守执行计划依赖，先核验地点再查询路线；有先后依赖的步骤分轮调用。"
                "只使用工具返回的真实candidate_id，禁止编造草稿编号。"
                "answer 仅写不超过160字的简短完成摘要，行程详情填写在结构化字段中；"
                "source 只需 kind 和 tool，省略可选 confidence、retrieved_at、note。"
                "沿用原任务的事实核验与来源要求，不把推断写成已核验事实。"
            )})
        return payload

    def _answer_payload(self, payload, schema):
        from agent.itinerary.experience import requested_midday_rest
        from agent.planning.intent import parse_intent, requested_day_dates
        from agent.planning.messages import user_request_texts
        from agent.planning.requests import (
            daily_sight_count_bounds,
            requested_place_checklist,
            requested_places,
        )
        from agent.prompting.compaction import compact_generation_evidence
        from agent.tools_local.control import ITINERARY_SCHEMA

        payload = deepcopy(payload)
        payload.pop("tools", None)
        payload["think"] = True
        query = "\n".join(user_request_texts(payload["messages"]))
        payload["messages"] = compact_generation_evidence(payload["messages"])
        # Registry discovery bounds MCP schema depth; final native generation
        # needs the authoritative schema, including deeply nested geo/source types.
        schema = _local_tool_schemas([{"function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}])[0]["function"]["parameters"]
        slots = parse_intent(query)
        constraints = {key: slots.get(key) for key in ("origin", "destination", "start_date", "end_date", "travelers", "budget_cny")}
        if constraints.get("start_date") and slots.get("days") and not constraints.get("end_date"):
            constraints["end_date"] = (date.fromisoformat(constraints["start_date"]) + timedelta(days=slots["days"] - 1)).isoformat()
        properties = schema.get("properties", {}).get("request_summary", {}).get("properties", {})
        for key, value in constraints.items():
            if key in properties and (key != "destination" or value):
                properties[key]["enum"] = [value]
        days = slots.get("days")
        base_predict = payload.get("options", {}).get("num_predict", self._max_output_tokens)
        if self._adaptive_output_tokens and isinstance(days, int) and days > 0:
            target_predict = min(base_predict, min(self._max_output_tokens, (days + 2) * 4096))
        else:
            target_predict = min(base_predict, self._max_output_tokens)
        payload["options"] = {**payload.get("options", {}), "num_predict": target_predict}
        if isinstance(days, int) and 1 <= days <= 7 and "days" in schema.get("properties", {}):
            schema["properties"]["days"].update(minItems=days, maxItems=days)
        if "answer" in schema.get("properties", {}):
            schema["properties"]["answer"]["maxLength"] = 360
        sight_bounds = daily_sight_count_bounds(query)
        needs_more_items = bool(
            requested_midday_rest(query)
            or sight_bounds and sight_bounds[0] is not None and sight_bounds[0] >= 3
            or len(requested_places(query)) >= 3
        )
        activity_guidance = (
            "每天按用户必去景点、用餐、午休和交通需要确定安排数量，不要为压缩项目数删掉必要活动；"
            "午休可按体力就近安排，也可以不单独安排；保留锁定预约、真实车次及接驳缓冲，不为缺午休反复修订；"
            if needs_more_items else "先安排核心游览，再为需要的用餐、休息和交通分别留出时段；写明每项起止时间；"
        )
        day_item = schema.get("properties", {}).get("days", {}).get("items", {}).get("properties", {}).get("items", {}).get("items", {})
        day_properties = schema.get("properties", {}).get("days", {}).get("items", {}).get("properties", {})
        calendar = requested_day_dates(slots)
        if calendar:
            day_properties["date"]["enum"] = calendar
        if not constraints.get("start_date") and "weather" in day_properties:
            day_properties["weather"]["enum"] = [None]
        if "time_slot" in day_item.get("properties", {}):
            day_item["properties"]["time_slot"]["pattern"] = _TIME_RANGE_PATTERN
        if "kind" in day_item.get("properties", {}):
            day_item["properties"]["kind"]["enum"] = ["attraction", "activity", "transport", "meal", "rest"]
        if "tips" in day_item.get("properties", {}):
            day_item["properties"]["tips"]["maxLength"] = 120
        sight_instruction = ""
        if sight_bounds:
            minimum, maximum = sight_bounds
            timeline = day_properties.pop("items")
            sights = {
                "type": "array",
                "description": "先选当天要游览的不同景点。这里只写名称，不写时间和餐休接驳。",
                "items": {"type": "string", "minLength": 1},
            }
            if minimum is not None:
                sights["minItems"] = minimum
            if maximum is not None:
                sights["maxItems"] = maximum
            day_properties["sights"] = sights
            timeline["description"] = "当天唯一的时间表，按开始时间排列。景点、用餐、休息和接驳各写一次，区间不能重叠。"
            day_properties["items"] = timeline
            day_schema = schema["properties"]["days"]["items"]
            day_schema["required"] = list(dict.fromkeys([*day_schema.get("required", []), "sights", "items"]))
            sight_instruction = (
                "\n先在 sights 中各写一个实际景点名，再把全部活动按起始时间放进唯一一张 items 时间表。"
                "items 中只游览 sights 列出的地点，景点标题照录清单中的名称。"
                "景点用 attraction，午餐用 meal，休息用 rest，接驳用 transport。"
                "同一活动只排一次，前一项结束后再开始下一项。每项 duration_min 必须等于起止时间相减。"
            )
        transport_items = schema.get("properties", {}).get("transport", {}).get("items", {}).get("properties", {})
        for name in ("route_steps", "alternatives"):
            if name in transport_items:
                transport_items[name].pop("minItems", None)
                transport_items[name]["maxItems"] = 1 if name == "alternatives" else 3
        payload["format"] = schema
        payload["messages"].append({"role": "user", "content": (
            "现在填写最终行程。系统会将你的JSON作为submit_answer参数提交并校验。"
            "本轮直接输出符合指定schema的JSON对象，不调用工具，不输出Markdown。"
            "answer只写不超过160字的完成摘要，点明天气或交通等尚未核验项；详细内容由结构字段提供，不重复写每天安排。"
            + activity_guidance +
            "time_slot必须为08:00-10:00这样的时间范围，不能填写上午、中午、下午；单日活动总时长不超过720分钟。"
            "交通填建议出发窗口、主步骤与备选。只使用已获得的证据，未知路线、票价、天气如实待确认，"
            "铁路候选 rows 按 columns 逐列对应，prices 中的席别按 price_columns 对应。"
            "用户明确想去的景点必须保留并各自单列，不得用攻略推荐替换。景点标题只写地点名，游览方式和描述写入tips，方便逐点定位与核验路线。"
            "地点没有工具核实的坐标时geo填null，不填写文字占位或凭常识猜测经纬度。"
            "source的可选confidence/retrieved_at/note可以省略。每条tips、instruction、summary简洁填写；住宿写入unconfirmed中的住宿建议，不放进每天items，不把整晚睡眠计入活动时长。长途抵达当天减少游览，活动时段不能重叠。预算分项与合计一致，日期与人数沿用本次需求。"
            "下列需求约束不可用天气参考日期或历史需求替换；日期未知时保持null，每天标第1天等，"
            "正文也明确日期未定：" + json.dumps(constraints, ensure_ascii=False)
            + (f"\n日程日期依序为{'、'.join(calendar)}，每个日期只写一次。" if calendar else "")
            + sight_instruction
            + ("\n" + checklist if (checklist := requested_place_checklist(query)) else "")
            + "\n原始需求（优先于攻略推荐）：\n" + query
        )})
        return payload

    def _prepare_generation_payload(
        self,
        payload: dict[str, Any],
        schema: dict[str, Any],
        source_messages: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], Any]:
        from agent.itinerary.assembler import (
            build_sight_plan_messages,
            sight_plan_schema,
            supports_deterministic_assembly,
        )
        from agent.planning.messages import user_request_texts

        query = "\n".join(user_request_texts(source_messages))
        ctx = supports_deterministic_assembly(query, source_messages)
        if ctx is None:
            return self._answer_payload(payload, schema), None
        result = deepcopy(payload)
        result.pop("tools", None)
        result["think"] = False
        result["messages"] = build_sight_plan_messages(source_messages, ctx)
        result["format"] = sight_plan_schema(ctx)
        plan_cap = (
            768
            if len(ctx.dates) == 1
            else min(2048, 448 + 384 * len(ctx.dates))
        )
        result["options"] = {
            **result.get("options", {}),
            "num_predict": min(
                result.get("options", {}).get("num_predict", self._max_output_tokens),
                plan_cap,
            ),
        }
        return result, ctx

    def _repair_payload(self, payload, schema):
        from agent.tools_local.control import ITINERARY_SCHEMA

        result = deepcopy(payload)
        result.pop("tools", None)
        result["think"] = True
        task_message = next((message for message in reversed(result["messages"]) if str(message.get("content") or "").startswith("【局部修正任务】\n")), None)
        if task_message is None:
            raise OllamaOutputError("MODEL_OUTPUT_INVALID")
        task = json.loads(task_message["content"].split("\n", 1)[1])
        schema = deepcopy(schema)
        schema["properties"]["candidate_id"]["enum"] = [task["candidate_id"]]
        paths = task.get("allowed_paths") or []
        schema["properties"]["changes"]["maxItems"] = min(10, len(paths)) if paths else 10
        if paths:
            variants = []
            for path in paths:
                target = deepcopy(ITINERARY_SCHEMA)
                for part in path.lstrip("/").split("/"):
                    part = part.replace("~1", "/").replace("~0", "~")
                    target = target.get("items", {}) if part.isdigit() else target.get("properties", {}).get(part, {})
                target = _local_tool_schemas([{"function": {"name": "local__submit_answer", "parameters": target}}])[0]["function"]["parameters"]
                if path.endswith("/alternatives"):
                    target.pop("minItems", None)
                    target["maxItems"] = 1
                elif path.endswith("/route_steps"):
                    target.pop("minItems", None)
                transport_path = re.fullmatch(r"(/transport/\d+)(?:/departure_window)?", path)
                if transport_path:
                    root = transport_path[1]
                    current_leg = (task.get("fields") or {}).get(root)
                    if not isinstance(current_leg, dict):
                        current_leg = (task.get("context") or {}).get(root)
                    if isinstance(current_leg, dict) and current_leg.get("status") == "self_arranged":
                        day_index = current_leg.get("day_index")
                        day_context = (task.get("context") or {}).get(f"/days/{day_index}") or {}
                        travel_date = current_leg.get("date") or day_context.get("date")
                        window = target if path.endswith("/departure_window") else target["properties"]["departure_window"]
                        window.update(type="string", pattern=_TIME_RANGE_PATTERN, description=(
                            f"{root}/departure_window，day_index={day_index}，date={travel_date}；"
                            "仅填写HH:MM-HH:MM，结束晚于开始，不含日期标签或游览后等文字。"
                        ))
                variants.append({"type": "object", "properties": {"path": {"type": "string", "enum": [path]}, "value": target}, "required": ["path", "value"], "additionalProperties": False})
            schema["properties"]["changes"]["items"] = variants[0] if len(variants) == 1 else {"oneOf": variants}
        # Previous complete drafts are expensive and can encourage full rewrites.
        control_ids = {call["id"] for message in result["messages"] for call in message.get("tool_calls") or []
                       if call["function"]["name"] in {"local__submit_answer", "local__revise_answer", "local__validate_itinerary"}}
        result["messages"] = [message for message in result["messages"] if not (
            message.get("tool_call_id") in control_ids or any(call["id"] in control_ids for call in message.get("tool_calls") or [])
            or str(message.get("content") or "").startswith("当前待修正草稿")
        )]
        result["format"] = schema
        result["options"]["num_predict"] = min(
            result["options"]["num_predict"], settings.ollama_repair_output_tokens,
        )
        result["messages"].append({"role": "user", "content": (
            "只输出candidate_id和changes的JSON，不输出整份行程。只替换allowed_paths中的错误字段；"
            "每个allowed_path最多提交一条change；若path是/days/N/items，value必须一次包含该日修订后的完整items数组，不能把数组拆成多条change。"
            "交通段的零起始索引以context字段为准：不同交通段必须使用各自索引，同一path只能出现一次；"
            "自行衔接（status=self_arranged）的departure_window必须为HH:MM-HH:MM且结束晚于开始，不能填写第1天、游览某地后等文字；按该/transport/N的实际day_index和date排时段，交通索引N不等于天数。"
            "同一交通段多个字段的修正合并到该path的一个value，不要重写或新增无关交通段。"
            "fields是这些字段的当前值。关联时间必须一致，每天不超过720分钟，不修改已核验班次和票价。"
            "missing_requested_rest仅为可选建议，不阻断提交，不为此重写日程；保留指定景点、锁定预约及真实班次。"
            "铁路候选附有suggested_change时，选一条并完整复制其path和value；from_name/to_name必须采用候选的实际车站（补站后缀），同时采用该候选的窗口、历时、票价、route_steps和source，不能只改数字而沿用旧车站。原始需求锁站与候选不符时保留待确认。"
            "field_errors的suggested_changes是程序按当前草稿计算的修正；默认优先采用完整给定value，但须遵循下述每日数量和指定地点规则，不要重复提交未变化的错误值。"
            "若用户要求每天至少安排景点且出现duplicate_activity，建议值仅作为同一活动时段的模板，不能改成rest或原样保留重复标题；只替换对应活动项为另一个本日未安排的具体景点，保留时段和其余安排，并清空旧geo、place_ids及tool来源，等待系统重新定位。"
            "daily_sight_count有suggested_changes时只修改列出的活动项，不要整天重写；若actual低于expected.min，补入新的独立景点，可替换非必要休息；若actual高于expected.max，按建议将可选景点改成休息，不触碰指定地点或固定活动。"
            "没有每日最低景点数要求时，每个duplicate_activity仍应采用对应活动的suggested_changes，必须一并处理全部重复项；保留首次游览，不得只改重复项的tips。不要只改duration_min，时长会被系统按时间范围重算。"
            "ambiguous_activity_place必须把并列的真实地点拆成当天独立活动，按原时间窗口分配不重叠时段；保留交通、用餐、休息和其他已确认景点。新拆出的活动不得复制原活动的geo、place_ids或来源证据，未重新核实的字段留空或降级。"
            "requested_place_missing必须在日程中实际安排field_errors指出的指定景点；不得用附近道路、入口或其他景点替代，也不得只写入tips、answer或unconfirmed。若同时存在daily_sight_count，必须同时满足每日数量，保留该指定景点及其他有效活动。"
            "必要时重排该日items，但不能删除有效活动来消除错误。住宿不要作为白天活动；移除住宿活动时，将现有住宿建议保留或补充到unconfirmed，并保留其中所有既有铁路、天气等待确认事项，不要放入活动tips。"
        )})
        return result

    def _fit_context(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = deepcopy(payload)
        requested = result["options"]["num_predict"]
        if result.get("tools"):
            requested = min(requested, settings.ollama_tool_output_tokens)
        schema_tokens = sum(
            estimate_tokens(json.dumps(result[key], ensure_ascii=False))
            for key in ("tools", "format") if result.get(key)
        )
        input_limit = self.max_context_tokens - requested - schema_tokens - 512
        history = compact_tool_results(result["messages"], input_limit)
        input_tokens = sum(estimate_tokens(json.dumps(m, ensure_ascii=False)) for m in history)
        if input_tokens > input_limit:
            # Only shorten assistant prose; user constraints, repair scope and
            # tool call/result identities remain intact in this model view.
            for message in history:
                if message.get("role") == "assistant" and len(str(message.get("content") or "")) > 1800:
                    message["content"] = collapse_old_turns([message])
            input_tokens = sum(estimate_tokens(json.dumps(m, ensure_ascii=False)) for m in history)
        headroom = self.max_context_tokens - input_tokens - schema_tokens - 512
        if self._adaptive_output_tokens:
            if headroom < min(1024, requested):
                raise OllamaOutputError("MODEL_CONTEXT_LIMIT")
            result["options"]["num_predict"] = min(requested, headroom)
        else:
            if headroom < requested:
                raise OllamaOutputError("MODEL_CONTEXT_LIMIT")
            result["options"]["num_predict"] = requested
        result["messages"] = history
        return result

    @staticmethod
    def _cap_request_budget(payload: dict[str, Any], usage: dict[str, int]) -> dict[str, Any]:
        token_budget = remaining_token_budget()
        if token_budget is None:
            return payload
        input_tokens = sum(
            estimate_tokens(json.dumps(message, ensure_ascii=False))
            for message in payload["messages"]
        ) + sum(
            estimate_tokens(json.dumps(payload[key], ensure_ascii=False))
            for key in ("tools", "format") if payload.get(key)
        )
        requested = payload["options"]["num_predict"]
        available = token_budget - usage["prompt_tokens"] - usage["completion_tokens"] - input_tokens - 512
        if available < min(1024, requested):
            raise BudgetExceededError("本次运行剩余 token 预算不足以发送完整模型请求")
        payload["options"]["num_predict"] = min(requested, available)
        return payload

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, temperature: float = 0.0, force_tool: str | None = None,
        max_tokens: int | None = None,
        defer_submit_generation: bool = False,
    ) -> LLMResponse:
        return await self.complete_streamed(
            messages, tools, model=model, temperature=temperature,
            force_tool=force_tool, max_tokens=max_tokens, on_answer=lambda _: None,
            defer_submit_generation=defer_submit_generation,
        )

    def _build_sight_plan_retry_payload(
        self,
        payload: dict[str, Any],
        sight_plan_ctx: Any,
        usage: dict[str, int],
    ) -> dict[str, Any]:
        """Upgrade a failed or truncated sight-plan attempt to staged reasoning."""
        retry_payload = deepcopy(payload)
        retry_payload["think"] = True
        retry_cap = min(
            self._max_output_tokens,
            max(2048, 1024 * len(sight_plan_ctx.dates)),
        )
        retry_payload["options"] = {
            **retry_payload.get("options", {}),
            "num_predict": max(
                int(retry_payload.get("options", {}).get("num_predict") or 0),
                retry_cap,
            ),
        }
        return self._cap_request_budget(self._fit_context(retry_payload), usage)

    async def complete_streamed(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, on_answer: Callable[[str], None], temperature: float = 0.0,
        force_tool: str | None = None, max_tokens: int | None = None,
        on_progress: Callable[[AnswerPhase], None] | None = None,
        on_thinking: Callable[[str], None] | None = None,
        defer_submit_generation: bool = False,
    ) -> LLMResponse:
        payload = self._payload(messages, tools, model, temperature, force_tool, max_tokens)
        remaining = remaining_seconds()
        if remaining is not None and remaining <= 0:
            raise TimeoutError("任务剩余时间已耗尽")
        timeout = min(self._timeout_s, remaining) if remaining is not None else self._timeout_s
        started = time.perf_counter()
        content = ""
        thinking = ""
        calls: list[dict[str, Any]] = []
        final: dict[str, Any] | None = None
        last_answer = ""
        last_thinking = ""
        last_phase: AnswerPhase = "model"
        output_error_code: str | None = None
        parse_recovery_attempted = False
        json_recovery_attempted = False
        thinking_recovery_attempted = False
        submit_tool = next((tool for tool in _local_tool_schemas(tools or []) if tool.get("function", {}).get("name") == "local__submit_answer"), None)
        schema = submit_tool["function"]["parameters"] if submit_tool else None
        sight_plan_ctx = None
        assembled_sight_plan = False
        if force_tool == "local__submit_answer" and schema:
            payload, sight_plan_ctx = self._prepare_generation_payload(payload, schema, messages)
        repairing = force_tool == "local__revise_answer"
        if repairing:
            revision_tool = next(tool for tool in tools or [] if tool.get("function", {}).get("name") == force_tool)
            payload = self._repair_payload(payload, revision_tool["function"]["parameters"])
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        cache_measured = True
        request_started = started
        max_attempts = 3
        try:
            for attempt in range(max_attempts):
                content, thinking, calls, final = "", "", [], None
                thinking_stalled: str | None = None
                last_stall_check_len = 0
                remaining = remaining_seconds()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("任务剩余时间已耗尽")
                json_mode = "format" in payload
                request_limit = settings.ollama_generation_timeout_s if json_mode and not repairing else self._timeout_s
                timeout = min(request_limit, remaining) if remaining is not None else request_limit
                request_started = time.perf_counter()
                request_payload = self._cap_request_budget(self._fit_context(payload), usage)
                before_model_request()
                record_attempt(
                    stage="ollama_request_start",
                    mode="repair" if repairing else "itinerary" if json_mode else "tools",
                    num_ctx=request_payload["options"]["num_ctx"],
                    num_predict=request_payload["options"]["num_predict"],
                )
                request_payload = redact_value(request_payload, credentials_only=self._local_privacy)
                async with self._client.stream("POST", "api/chat", json=request_payload, timeout=timeout) as response:
                    if response.status_code == 500 and (
                        parse_recovery_attempted
                        or attempt == 0 and request_payload.get("tools") and not json_mode and schema
                    ) and _is_tool_parse_error(await response.aread()):
                        if parse_recovery_attempted:
                            raise OllamaOutputError("MODEL_TOOL_PARSE_FAILED")
                        parse_recovery_attempted = True
                        record_attempt(stage="ollama_tool_parse_recovery", error_code="LOCAL_TOOL_PARSE_INVALID")
                        if defer_submit_generation and [
                            (tool.get("function") or {}).get("name")
                            for tool in request_payload["tools"]
                        ] == ["local__submit_answer"]:
                            remaining = remaining_seconds()
                            if remaining is not None and remaining <= 0:
                                raise TimeoutError("任务剩余时间已耗尽")
                            # Reuse the existing intent marker: the runtime
                            # still generates and validates a real candidate.
                            calls = self.normalize_message({"tool_calls": [{"function": {
                                "name": "local__submit_answer", "arguments": {},
                            }}]})["tool_calls"]
                            content = ""
                            on_answer("")
                            record_attempt(stage="ollama_tool_parse_deferred", mode="submit_intent")
                            break
                        if attempt + 1 >= max_attempts:
                            raise OllamaOutputError("MODEL_TOOL_PARSE_FAILED")
                        payload, sight_plan_ctx = self._prepare_generation_payload(payload, schema, messages)
                        on_answer("")
                        continue
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except (ValueError, TypeError) as error:
                            raise OllamaOutputError("MODEL_STREAM_INCOMPLETE") from error
                        if not isinstance(chunk, dict):
                            raise OllamaOutputError("MODEL_STREAM_INCOMPLETE")
                        if chunk.get("error"):
                            raise OllamaOutputError("MODEL_UPSTREAM_ERROR")
                        message = chunk.get("message") or {}
                        content += message.get("content") or ""
                        thinking += message.get("thinking") or ""
                        if on_thinking is not None and thinking != last_thinking:
                            on_thinking(thinking)
                            last_thinking = thinking
                        calls.extend(self.normalize_message(message).get("tool_calls") or [])
                        submissions = [answer_snapshot(content)] if json_mode else [
                            answer_snapshot(call["function"]["arguments"])
                            for call in calls if call["function"]["name"] in {"submit_answer", "local__submit_answer"}
                        ]
                        answer = submissions[0][0] if submissions else content if not calls else ""
                        if answer != last_answer:
                            on_answer(answer)
                            last_answer = answer
                        phase: AnswerPhase = (
                            "itinerary"
                            if submissions and submissions[0][1]
                            else "answer"
                            if answer
                            else "thinking"
                            if thinking and not calls
                            else "model"
                        )
                        if on_progress is not None and phase != last_phase:
                            on_progress(phase)
                            last_phase = phase
                        if chunk.get("done"):
                            final = chunk
                        elif (
                            request_payload.get("think") is True
                            and not content
                            and not calls
                            and (
                                len(thinking) - last_stall_check_len >= 200
                                or (time.perf_counter() - request_started) >= (35.0 if repairing else 75.0)
                            )
                        ):
                            last_stall_check_len = len(thinking)
                            stall_reason = _detect_thinking_stall(
                                thinking,
                                elapsed_s=time.perf_counter() - request_started,
                                repairing=repairing,
                            )
                            if stall_reason is not None:
                                thinking_stalled = stall_reason
                                break
                if thinking_stalled:
                    if not thinking_recovery_attempted and attempt + 1 < max_attempts:
                        thinking_recovery_attempted = True
                        record_attempt(
                            stage="ollama_thinking_recovery",
                            mode="repair" if repairing else "itinerary",
                            reason=thinking_stalled,
                            thinking_chars=len(thinking),
                            duration_ms=int((time.perf_counter() - request_started) * 1000),
                        )
                        on_answer("")
                        last_answer = ""
                        if on_thinking is not None:
                            on_thinking("")
                        last_thinking = ""
                        payload = deepcopy(payload)
                        payload["think"] = False
                        current_predict = int(payload.get("options", {}).get("num_predict") or self._max_output_tokens)
                        payload["options"] = {
                            **payload.get("options", {}),
                            "num_predict": min(current_predict, 4096 if repairing else 8192),
                        }
                        payload["messages"] = [
                            *payload["messages"],
                            {"role": "user", "content": "请直接输出最终JSON，不要展开冗长思考。"},
                        ]
                        continue
                    raise OllamaOutputError("MODEL_THINKING_LOOP", usage=usage)
                if final is None:
                    raise OllamaOutputError("MODEL_STREAM_INCOMPLETE")
                usage["prompt_tokens"] += final.get("prompt_eval_count") or 0
                usage["completion_tokens"] += final.get("eval_count") or 0
                cached = final.get("prompt_eval_cached_count")
                if cache_measured and type(cached) is int and cached >= 0:
                    usage["cached_tokens"] = usage.get("cached_tokens", 0) + cached
                else:
                    cache_measured = False
                    usage.pop("cached_tokens", None)
                record_attempt(stage="ollama_request", mode="repair" if repairing else "itinerary" if json_mode else "tools",
                               duration_ms=int((time.perf_counter() - request_started) * 1000),
                               prompt_tokens=final.get("prompt_eval_count") or 0, completion_tokens=final.get("eval_count") or 0,
                               done_reason=final.get("done_reason"))
                if json_mode:
                    if final.get("done_reason") == "length":
                        from agent.itinerary.validation import active_itinerary_repair

                        if not json_recovery_attempted and attempt + 1 < max_attempts and sight_plan_ctx is not None and not repairing:
                            retry_payload = self._build_sight_plan_retry_payload(payload, sight_plan_ctx, usage)
                            if (
                                retry_payload["options"]["num_predict"] > request_payload["options"]["num_predict"]
                                or not request_payload.get("think")
                            ):
                                json_recovery_attempted = True
                                payload = retry_payload
                                on_answer("")
                                last_answer = ""
                                if on_thinking is not None:
                                    on_thinking("")
                                last_thinking = ""
                                record_attempt(
                                    stage="ollama_reasoning_retry",
                                    mode="itinerary",
                                    think=True,
                                    num_predict=payload["options"]["num_predict"],
                                )
                                continue
                        elif not json_recovery_attempted and attempt + 1 < max_attempts and active_itinerary_repair.get():
                            retry_payload = deepcopy(payload)
                            retry_cap = min(
                                max_tokens if max_tokens is not None else self._max_output_tokens,
                                self._max_output_tokens,
                            )
                            retry_payload["options"]["num_predict"] = retry_cap
                            retry_payload = self._cap_request_budget(self._fit_context(retry_payload), usage)
                            if retry_payload["options"]["num_predict"] > request_payload["options"]["num_predict"]:
                                json_recovery_attempted = True
                                payload = retry_payload
                                on_answer("")
                                last_answer = ""
                                if on_thinking is not None:
                                    on_thinking("")
                                last_thinking = ""
                                record_attempt(stage="ollama_output_limit_recovery",
                                               mode="repair" if repairing else "itinerary",
                                               num_predict=payload["options"]["num_predict"])
                                continue
                        raise OllamaOutputError("MODEL_OUTPUT_LIMIT")
                    try:
                        arguments = json.loads(content)
                    except ValueError as error:
                        if not json_recovery_attempted and attempt + 1 < max_attempts and sight_plan_ctx is not None and not repairing:
                            json_recovery_attempted = True
                            payload = self._build_sight_plan_retry_payload(payload, sight_plan_ctx, usage)
                            on_answer("")
                            last_answer = ""
                            if on_thinking is not None:
                                on_thinking("")
                            last_thinking = ""
                            record_attempt(
                                stage="ollama_reasoning_retry",
                                mode="itinerary",
                                think=True,
                                error_code="SIGHT_PLAN_INVALID",
                                num_predict=payload["options"]["num_predict"],
                            )
                            continue
                        raise OllamaOutputError("MODEL_OUTPUT_INVALID") from error
                    if not isinstance(arguments, dict):
                        if not json_recovery_attempted and attempt + 1 < max_attempts and sight_plan_ctx is not None and not repairing:
                            json_recovery_attempted = True
                            payload = self._build_sight_plan_retry_payload(payload, sight_plan_ctx, usage)
                            on_answer("")
                            last_answer = ""
                            if on_thinking is not None:
                                on_thinking("")
                            last_thinking = ""
                            record_attempt(
                                stage="ollama_reasoning_retry",
                                mode="itinerary",
                                think=True,
                                error_code="SIGHT_PLAN_INVALID",
                                num_predict=payload["options"]["num_predict"],
                            )
                            continue
                        raise OllamaOutputError("MODEL_OUTPUT_INVALID")
                    if not repairing:
                        if sight_plan_ctx is not None:
                            from agent.itinerary.assembler import (
                                assemble_provisional_itinerary,
                            )

                            try:
                                arguments = assemble_provisional_itinerary(
                                    arguments, sight_plan_ctx, messages
                                )
                            except (ValueError, TypeError, KeyError) as error:
                                if not json_recovery_attempted and attempt + 1 < max_attempts:
                                    json_recovery_attempted = True
                                    payload = self._build_sight_plan_retry_payload(payload, sight_plan_ctx, usage)
                                    on_answer("")
                                    last_answer = ""
                                    if on_thinking is not None:
                                        on_thinking("")
                                    last_thinking = ""
                                    record_attempt(
                                        stage="ollama_reasoning_retry",
                                        mode="itinerary",
                                        think=True,
                                        error_code="SIGHT_PLAN_REJECTED",
                                        num_predict=payload["options"]["num_predict"],
                                    )
                                    continue
                                raise OllamaOutputError("MODEL_OUTPUT_INVALID") from error
                            assembled_sight_plan = True
                        else:
                            _drop_sight_plan(arguments)
                            _reconcile_budget(arguments)
                            arguments = self.prepare_itinerary(arguments)
                    calls = self.normalize_message({"tool_calls": [{"function": {"name": "local__revise_answer" if repairing else "local__submit_answer", "arguments": arguments}}]})["tool_calls"]
                    content = ""
                    break
                from agent.planning.intent import parse_intent
                from agent.planning.messages import user_request_texts

                query = "\n".join(user_request_texts(messages))

                needs_submission = not calls and bool(parse_intent(query).get("days"))
                empty_submit = False
                if len(calls) == 1 and calls[0]["function"]["name"] == "local__submit_answer":
                    try:
                        empty_submit = json.loads(calls[0]["function"]["arguments"]) == {}
                    except (ValueError, TypeError):
                        empty_submit = False
                if schema and (empty_submit or needs_submission):
                    if defer_submit_generation:
                        calls = self.normalize_message({"tool_calls": [{"function": {"name": "local__submit_answer", "arguments": {}}}]})["tool_calls"]
                        content = ""
                        break
                    if attempt + 1 >= max_attempts:
                        raise OllamaOutputError("MODEL_STREAM_INCOMPLETE", usage=usage)
                    payload, sight_plan_ctx = self._prepare_generation_payload(payload, schema, messages)
                    if last_answer:
                        on_answer("")
                        last_answer = ""
                    if on_thinking is not None and last_thinking:
                        on_thinking("")
                        last_thinking = ""
                    continue
                break
            else:
                if final is None:
                    raise OllamaOutputError("MODEL_STREAM_INCOMPLETE", usage=usage)
            if on_progress is not None:
                on_progress("validating")
        except httpx.TimeoutException as error:
            on_answer("")
            if on_thinking is not None:
                on_thinking("")
            # A stalled call must leave a duration behind; otherwise a 3-minute
            # hang looks like a silent gap in the trace.
            record_attempt(
                stage="ollama_request_failed",
                error_code="TIMEOUT",
                duration_ms=int((time.perf_counter() - request_started) * 1000),
                timeout_s=round(float(timeout), 1),
                remaining_s=remaining_seconds(),
            )
            failure = APITimeoutError(request=error.request)
            failure.usage = dict(usage)
            raise failure from error
        except httpx.HTTPStatusError as error:
            on_answer("")
            if on_thinking is not None:
                on_thinking("")
            record_attempt(
                stage="ollama_request_failed",
                error_code="HTTP_STATUS",
                status_code=getattr(error.response, "status_code", None),
                duration_ms=int((time.perf_counter() - request_started) * 1000),
            )
            failure = APIStatusError(
                "本地模型服务拒绝请求",
                response=error.response,
                body=_response_excerpt(error.response),
            )
            failure.usage = dict(usage)
            raise failure from error
        except httpx.RequestError as error:
            on_answer("")
            if on_thinking is not None:
                on_thinking("")
            failure = APIConnectionError(message="无法连接本地 Ollama 服务", request=error.request)
            failure.usage = dict(usage)
            raise failure from error
        except OllamaOutputError as error:
            output_error_code = error.code
            error.usage = dict(usage)
            on_answer("")
            if on_thinking is not None:
                on_thinking("")
            raise
        except BaseException as error:
            error.usage = dict(usage)
            on_answer("")
            if on_thinking is not None:
                on_thinking("")
            raise
        finally:
            record_attempt(
                stage="ollama", duration_ms=int((time.perf_counter() - started) * 1000),
                remaining_s=remaining_seconds(),
                error_code=output_error_code,
                done_reason=final.get("done_reason") if final else None,
                prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
            )
        result = {"role": "assistant", "content": content}
        if calls:
            result["tool_calls"] = calls
        return LLMResponse(
            message=result, latency_ms=int((time.perf_counter() - started) * 1000),
            usage=usage,
            finish_reason="tool_calls" if calls else (final or {}).get("done_reason", "stop"),
            assembled_sight_plan=assembled_sight_plan,
            thinking=thinking,
        )

    def normalize_message(self, raw_message: Any) -> dict[str, Any]:
        if not isinstance(raw_message, dict):
            raise TypeError("Ollama 消息必须为对象")
        message = {"role": "assistant", "content": raw_message.get("content") or ""}
        calls = []
        for call in raw_message.get("tool_calls") or []:
            function = call["function"]
            args = function.get("arguments", {})
            calls.append({
                "id": call.get("id") or "ollama_" + uuid4().hex[:12], "type": "function",
                "function": {"name": function["name"], "arguments": (
                    args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                )},
            })
        if calls:
            message["tool_calls"] = calls
        return message

    def estimate_cost(self, usage: dict[str, int], model: str) -> float:
        return 0.0
