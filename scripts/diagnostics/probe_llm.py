"""Opt-in OpenAI-compatible capability probe; never prints credentials or response bodies."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dotenv import dotenv_values

from agent.paths import env_file_path

_ENV_REF = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather", "description": "Look up weather for a city",
        "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}},
            "required": ["city"], "additionalProperties": False,
        },
    },
}]


@dataclass
class ProbeResult:
    label: str
    model: str
    reachable: bool = False
    auth_ok: bool = False
    latency_ms: list[int] = field(default_factory=list)
    tool_calling: bool = False
    parallel_tool_calls: bool = False
    tool_role_accepted: bool = False
    structured_content_null_ok: bool = False
    cached_tokens_reported: bool = False
    usage_reported: bool = False
    error_kind: str = ""
    error_detail: str = ""

    def summary(self) -> dict:
        data = asdict(self)
        data["p50_ms"] = int(statistics.median(self.latency_ms)) if self.latency_ms else 0
        del data["latency_ms"]
        return data


def _response(response: httpx.Response, result: ProbeResult) -> dict | None:
    if response.status_code in (401, 403):
        result.error_kind, result.error_detail = "AUTH", f"HTTP {response.status_code}"
    elif response.status_code == 404:
        result.error_kind, result.error_detail = "ENDPOINT", "HTTP 404"
    elif response.status_code >= 400:
        result.error_kind, result.error_detail = "HTTP", f"HTTP {response.status_code}"
    else:
        try:
            payload = response.json()
            if isinstance(payload, dict):
                return payload
        except (ValueError, TypeError):
            pass
        result.error_kind, result.error_detail = "PROTOCOL", "Invalid JSON response"
    return None


def _message(payload: dict, result: ProbeResult) -> dict | None:
    try:
        message = payload["choices"][0]["message"]
        if isinstance(message, dict):
            return message
    except (KeyError, IndexError, TypeError):
        pass
    result.error_kind, result.error_detail = "PROTOCOL", "Missing assistant message"
    return None


async def probe_one(
    label: str, base_url: str, model: str, key: str, *,
    client: httpx.AsyncClient,
) -> ProbeResult:
    result = ProbeResult(label=label, model=model)
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {key}"}

    async def post(body: dict) -> dict | None:
        started = time.perf_counter()
        try:
            response = await client.post(url, headers=headers, json=body)
        except httpx.RequestError as error:
            result.error_kind, result.error_detail = "NETWORK", type(error).__name__
            return None
        result.latency_ms.append(int((time.perf_counter() - started) * 1000))
        return _response(response, result)

    basic = {"model": model, "messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 8}
    for _ in range(3):
        payload = await post(basic)
        if payload is None:
            return result
    result.reachable = result.auth_ok = True
    usage = payload.get("usage")
    result.usage_reported = isinstance(usage, dict) and "prompt_tokens" in usage and "completion_tokens" in usage
    details = (usage or {}).get("prompt_tokens_details") if isinstance(usage, dict) else None
    result.cached_tokens_reported = isinstance(details, dict) and "cached_tokens" in details

    question = {"role": "user", "content": "Use the tool for Hangzhou weather"}
    tool_body = {"model": model, "messages": [question], "tools": TOOLS, "tool_choice": "auto"}
    payload = await post(tool_body)
    if payload is None:
        if result.error_kind == "HTTP":
            result.error_kind = "TOOLS_UNSUPPORTED"
        return result
    message = _message(payload, result)
    if message is None:
        return result
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list) or not calls or not isinstance(calls[0], dict) or not calls[0].get("id"):
        result.error_kind, result.error_detail = "NO_TOOL_CALLS", "No native tool call returned"
        return result
    result.tool_calling = True
    replay = [question, message, {
        "role": "tool", "tool_call_id": calls[0]["id"],
        "content": json.dumps({"ok": True, "weather": "rain"}),
    }]
    payload = await post({"model": model, "messages": replay, "tools": TOOLS})
    if payload is None:
        result.error_kind = "TOOL_ROLE_REJECTED" if result.error_kind == "HTTP" else result.error_kind
        return result
    if _message(payload, result) is None:
        return result
    result.tool_role_accepted = True
    result.structured_content_null_ok = "content" in message and message["content"] is None

    payload = await post({
        **tool_body,
        "messages": [{"role": "user", "content": "Use tools for Hangzhou and Shanghai weather at once"}],
        "parallel_tool_calls": True,
    })
    if payload is None:
        if result.error_kind == "HTTP":
            result.error_kind = "CAPABILITY"
        return result
    message = _message(payload, result)
    if message is None:
        return result
    result.parallel_tool_calls = len(message.get("tool_calls") or []) >= 2
    if not result.parallel_tool_calls or not result.usage_reported:
        result.error_kind, result.error_detail = "CAPABILITY", "Missing parallel calls or token usage"
    return result


def targets_from_config(path: Path, env: dict[str, str]) -> tuple[list[tuple[str, str, str, str]], list[str]]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("version") != 1 or not isinstance(config.get("providers"), list):
        raise ValueError("Invalid providers configuration")
    targets = []
    skipped = []
    for item in config["providers"]:
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k] for k in ("id", "base_url", "key_env", "model")):
            raise ValueError("Invalid provider entry")
        match = _ENV_REF.fullmatch(item["base_url"])
        if match is None:
            raise ValueError("Provider URL must reference an environment variable")
        url = env.get(match.group(1), "").strip()
        key = env.get(item["key_env"], "").strip()
        if not url or not key:
            skipped.append(item["id"])
        else:
            targets.append((item["id"], url, item["model"], key))
    return targets, skipped


def _merged_env() -> dict[str, str]:
    merged: dict[str, str] = {}
    dotenv_path = env_file_path()
    if dotenv_path.is_file():
        for key, value in dotenv_values(dotenv_path).items():
            if isinstance(key, str) and isinstance(value, str):
                merged[key] = value
    merged.update(os.environ)
    return merged


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/providers.yaml"))
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path (written automatically in --live mode)")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--key-env")
    parser.add_argument("--live", action="store_true", help="Send live requests directly")
    args = parser.parse_args()
    env = _merged_env()
    direct = (args.base_url, args.model, args.key_env)
    if any(direct) and not all(direct):
        parser.error("--base-url, --model and --key-env must be provided together")
    if all(direct):
        key = env.get(args.key_env, "").strip()
        targets = [(args.key_env, args.base_url, args.model, key)] if key else []
        skipped = [] if key else [args.key_env]
    else:
        targets, skipped = targets_from_config(args.config, env)
    results = []
    if args.live and targets:
        for _, url, _, _ in targets:
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                parser.error("Invalid provider URL")
        async with httpx.AsyncClient(trust_env=False, timeout=60.0) as client:
            results = await asyncio.gather(*(
                probe_one(label, url, model, key, client=client)
                for label, url, model, key in targets
            ))
    report = {
        "mode": "live" if args.live else "offline",
        "results": [result.summary() for result in results],
        "skipped": skipped if args.live else [label for label, *_ in targets] + skipped,
    }
    out_path = args.out if args.out is not None else (Path("artifacts/probe/llm-probe.json") if args.live else None)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return int(args.live and (not results or not all(
        r.tool_calling and r.tool_role_accepted and r.parallel_tool_calls and r.usage_reported
        for r in results
    )))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
