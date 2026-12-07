"""Parsers for pasted Rednote share tokens/URLs and booking confirmation screenshots."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import re
from typing import Any

log = logging.getLogger(__name__)

from agent.itinerary.locks import parse_booking_lock_text
from agent.runtime.tool_cards import (
    compute_item_route_proximity,
    extract_card_place_candidate,
)
from agent.security import redact_credentials

MAX_IMAGE_BYTES = 2_097_152
MAX_PASTE_TEXT_CHARS = 20_000
MAX_DESTINATION_CHARS = 120
_MAX_IMAGE_DATA_URL_CHARS = 3_145_728

_IMAGE_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "png": (b"\x89PNG\r\n\x1a\n",),
    "jpeg": (b"\xff\xd8\xff",),
    "webp": (b"RIFF",),
}

_DATA_IMAGE_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)
_XHS_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:xhslink\.com|xiaohongshu\.com)/[A-Za-z0-9_/?=&.%-]+",
    re.IGNORECASE,
)
_XHS_BOILERPLATE_RE = re.compile(
    r"(?:复制本条信息[，,]?打开[【\[]?小红书[】\]]?查看(?:笔记|全部)?|"
    r"打开[【\[]?小红书[】\]]?App|小红书\s*app|来自小红书|\b\d+\s*小红书\b)",
    re.IGNORECASE,
)
_XHS_SHARE_CUE_RE = re.compile(
    r"xhslink\.com|xiaohongshu\.com|小红书|打开【?小红书】?|复制本条信息",
    re.IGNORECASE,
)
_QUOTED_SPOT_RE = re.compile(r"[「“\"《【]([^」”\"》】\n]{2,18})[」”\"》】]")
_PLACE_SUFFIX_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9·]{2,12}"
    r"(?:博物馆|纪念馆|美术馆|风景区|旅游区|动物园|植物园|水族馆|游乐园|公园|广场|"
    r"老街|古镇|古街|步行街|夜市|早市|菜市场|市场|书店|咖啡馆|咖啡|茶馆|茶室|面馆|"
    r"饭店|餐馆|餐厅|酒楼|菜馆|火锅|烧烤|小吃店|小吃|寺|庙|塔|桥|湖|山|园|巷|街|路|馆|阁|祠|堂|坊|里))"
)
_FOOD_HINT_RE = re.compile(
    r"餐厅|餐馆|饭店|面馆|酒楼|菜馆|火锅|烧烤|小吃|咖啡|茶馆|茶室|甜品|早餐|午餐|晚餐|夜宵|美食|生煎|小笼|汤包|老店|点心|早点|必吃|逛吃"
)
_STOPWORDS = frozenset({
    "小红书", "查看笔记", "打开小红书", "当地攻略", "旅游攻略", "避坑指南", "行程推荐",
    "美食推荐", "打卡", "笔记", "分享", "酒店", "民宿", "高铁", "火车", "地铁", "机场",
})


def is_rednote_share_text(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    return bool(_XHS_SHARE_CUE_RE.search(raw))


def build_booking_lock_summary(booking: dict[str, Any] | None) -> str:
    """Format a normalized booking dict into a deterministic lock command string."""
    if not isinstance(booking, dict):
        return ""
    kind = str(booking.get("kind") or "")
    if kind == "rail":
        code = str(booking.get("train_code") or "").upper()
        if not code:
            return ""
        parts = [
            f"{booking['travel_date']}" if booking.get("travel_date") else "",
            f"{code}次",
            (
                f"{booking.get('from_station') or ''}{'→' if booking.get('from_station') and booking.get('to_station') else ''}{booking.get('to_station') or ''}"
            ).strip(),
            (
                f"{booking.get('start_time')}-{booking.get('arrive_time')}"
                if booking.get("start_time") and booking.get("arrive_time")
                else str(booking.get("start_time") or "")
            ),
            str(booking.get("seat") or "二等座"),
        ]
        return " ".join(p for p in parts if p)
    if kind == "flight":
        fno = str(booking.get("flight_no") or "").upper()
        if not fno:
            return ""
        parts = [
            f"{booking['travel_date']}" if booking.get("travel_date") else "",
            f"{fno}航班",
            (
                f"{booking.get('from_airport') or ''}{'→' if booking.get('from_airport') and booking.get('to_airport') else ''}{booking.get('to_airport') or ''}"
            ).strip(),
            (
                f"{booking.get('start_time')}-{booking.get('arrive_time')}"
                if booking.get("start_time") and booking.get("arrive_time")
                else str(booking.get("start_time") or "")
            ),
            str(booking.get("cabin") or "经济舱"),
        ]
        return " ".join(p for p in parts if p)
    if kind == "stay":
        hotel = str(booking.get("hotel_name") or "").strip()
        if not hotel:
            return ""
        date_prefix = f"{booking['checkin_date']} " if booking.get("checkin_date") else ""
        return f"入住{date_prefix}{hotel}".strip()
    return ""


def _clean_candidate_name(raw: str, destination: str = "") -> str:
    text = re.sub(r"^(?:\d+[.、)）]\s*|[-*•]+\s*|推荐|打卡|必去|去吃|顺便去|上午|下午|晚上)", "", raw).strip()
    text = re.sub(r"[#＃].*$", "", text).strip(" \t·—-，,。！!：:")
    if len(text) < 2 or len(text) > 18:
        return ""
    if text in _STOPWORDS:
        return ""
    dest_clean = destination.removesuffix("市").strip()
    if dest_clean and text == dest_clean:
        return ""
    if re.fullmatch(r"[A-Za-z0-9_:/.-]+", text):
        return ""
    return text


def parse_rednote_share_text(
    text: str,
    *,
    destination: str = "",
    itinerary: dict[str, Any] | None = None,
    known_geos: dict[str, tuple[float, float]] | None = None,
    extra_detail_text: str = "",
) -> dict[str, Any]:
    """Extract note metadata and candidate spots/restaurants from a pasted Rednote share snippet."""
    raw = str(text or "").strip()[:MAX_PASTE_TEXT_CHARS]
    destination = str(destination or "").strip()[:MAX_DESTINATION_CHARS]
    extra_detail_text = str(extra_detail_text or "").strip()[:MAX_PASTE_TEXT_CHARS]
    url_match = _XHS_URL_RE.search(raw)
    share_url = url_match.group(0).rstrip("，,。；;）)】」") if url_match else ""

    cleaned = _XHS_URL_RE.sub(" ", raw)
    cleaned = _XHS_BOILERPLATE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"#[^\s#]{1,24}#?", " ", cleaned)
    if extra_detail_text:
        cleaned = f"{cleaned}\n{extra_detail_text}".strip()

    lines = [re.sub(r"\s+", " ", line).strip() for line in re.split(r"[\r\n]+", cleaned) if line.strip()]
    note_title = ""
    for bracket in re.finditer(r"【([^】]{2,40})】", raw):
        cand_title = bracket.group(1).strip()
        if "小红书" not in cand_title:
            note_title = cand_title
            break
    if not note_title and lines:
        note_title = re.sub(r"^[【\[]?小红书[】\]]?\s*[:：]?\s*", "", lines[0]).strip()[:60]

    candidates: list[tuple[str, str]] = []
    seen_names: set[str] = set()

    def _add_candidate(name: str, context: str) -> None:
        clean_name = _clean_candidate_name(name, destination=destination)
        if not clean_name:
            return
        key = clean_name.casefold()
        if key in seen_names:
            return
        seen_names.add(key)
        candidates.append((clean_name, context))

    for segment in lines:
        for q_match in _QUOTED_SPOT_RE.finditer(segment):
            if q_match.group(1) != note_title:
                _add_candidate(q_match.group(1), segment)
        if re.match(r"^(?:\d+[.、)）]|[-*•])", segment):
            head = re.split(r"[：:—\-（(，,]", re.sub(r"^(?:\d+[.、)）]\s*|[-*•]\s*)", "", segment), maxsplit=1)[0]
            _add_candidate(head, segment)
        for p_match in _PLACE_SUFFIX_RE.finditer(segment):
            _add_candidate(p_match.group(1), segment)
        extracted = extract_card_place_candidate(segment)
        if extracted and extracted != note_title:
            _add_candidate(extracted, segment)

    if not candidates and note_title:
        for part in re.split(r"[+＋、/｜|，,]+", note_title):
            extracted = extract_card_place_candidate(part) or part
            _add_candidate(extracted, note_title)

    places: list[dict[str, Any]] = []
    for idx, (name, context) in enumerate(candidates[:10]):
        category = "food" if _FOOD_HINT_RE.search(f"{name} {context}") else "spot"
        entry: dict[str, Any] = {
            "id": f"xhs-paste-{idx}",
            "name": name,
            "category": category,
            "note": context[:100] if context != name else "",
        }
        if isinstance(itinerary, dict):
            prox = compute_item_route_proximity(
                f"{name} {context}".strip(),
                itinerary,
                known_geos=known_geos,
            )
            if prox is not None:
                entry["proximity"] = prox
        places.append(entry)

    return {
        "mode": "rednote_share",
        "share_url": share_url,
        "note_title": note_title or "小红书分享笔记",
        "places": places,
    }


def _extract_json_block(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    cand = fenced.group(1) if fenced else raw
    if not cand.startswith("{"):
        brace = re.search(r"\{.*\}", cand, re.DOTALL)
        cand = brace.group(0) if brace else ""
    if not cand:
        return None
    try:
        parsed = json.loads(cand)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _normalize_vision_booking(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    raw_text = str(payload.get("raw_text") or "").strip()
    kind = str(payload.get("kind") or "").lower().strip()

    if kind == "rail" and payload.get("train_code"):
        booking = {
            "kind": "rail",
            "train_code": str(payload.get("train_code") or "").upper(),
            "from_station": str(payload.get("from_station") or ""),
            "to_station": str(payload.get("to_station") or ""),
            "start_time": str(payload.get("start_time") or ""),
            "arrive_time": str(payload.get("arrive_time") or ""),
            "travel_date": str(payload.get("travel_date") or ""),
            "seat": str(payload.get("seat") or "二等座"),
        }
        if booking["train_code"] and (booking["start_time"] or booking["from_station"]):
            return booking, build_booking_lock_summary(booking)

    if kind == "flight" and (payload.get("flight_no") or payload.get("train_code")):
        booking = {
            "kind": "flight",
            "flight_no": str(payload.get("flight_no") or payload.get("train_code") or "").upper(),
            "from_airport": str(payload.get("from_airport") or payload.get("from_station") or ""),
            "to_airport": str(payload.get("to_airport") or payload.get("to_station") or ""),
            "start_time": str(payload.get("start_time") or ""),
            "arrive_time": str(payload.get("arrive_time") or ""),
            "travel_date": str(payload.get("travel_date") or ""),
            "cabin": str(payload.get("cabin") or payload.get("seat") or "经济舱"),
        }
        if booking["flight_no"] and (booking["start_time"] or booking["from_airport"]):
            return booking, build_booking_lock_summary(booking)

    if kind == "stay" and payload.get("hotel_name"):
        booking = {
            "kind": "stay",
            "hotel_name": str(payload.get("hotel_name") or "").strip(),
            "checkin_date": str(payload.get("checkin_date") or payload.get("travel_date") or ""),
        }
        if booking["hotel_name"]:
            return booking, build_booking_lock_summary(booking)

    if raw_text:
        parsed_lock = parse_booking_lock_text(raw_text)
        if parsed_lock is not None:
            return parsed_lock, build_booking_lock_summary(parsed_lock) or raw_text
    return None, ""


def _decode_and_validate_image(image_data_url: str) -> tuple[str, str]:
    raw = str(image_data_url or "").strip()
    if len(raw) > _MAX_IMAGE_DATA_URL_CHARS:
        raise ValueError("图片体积超过 2MB 上限，请压缩后重试。")
    match = _DATA_IMAGE_RE.match(raw)
    if not match:
        raise ValueError("仅支持 PNG、JPEG 或 WEBP 格式的 Base64 图片。")

    fmt = match.group(1).lower()
    if fmt == "jpg":
        fmt = "jpeg"
    b64_data = re.sub(r"\s+", "", match.group(2))
    if len(b64_data) > ((MAX_IMAGE_BYTES + 2) // 3) * 4 + 4:
        raise ValueError("图片体积超过 2MB 上限，请压缩后重试。")
    try:
        decoded = base64.b64decode(b64_data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("图片数据编码无效，请重新粘贴或上传。") from exc
    if not decoded or len(decoded) > MAX_IMAGE_BYTES:
        raise ValueError("图片体积超过 2MB 上限，请压缩后重试。")

    signatures = _IMAGE_SIGNATURES.get(fmt, ())
    if not any(decoded.startswith(sig) for sig in signatures):
        raise ValueError("图片内容与声明格式不符，请上传有效的 PNG、JPEG 或 WEBP 图片。")
    if fmt == "webp" and (len(decoded) < 12 or decoded[8:12] != b"WEBP"):
        raise ValueError("图片内容与声明格式不符，请上传有效的 PNG、JPEG 或 WEBP 图片。")
    return fmt, b64_data


async def parse_booking_image_payload(
    image_data_url: str,
    *,
    llm_provider: Any = None,
    model: str = "",
    router: Any = None,
    profile_id: str | None = None,
) -> dict[str, Any]:
    """Validate an uploaded booking screenshot and extract lock fields via vision LLM when available."""
    fmt, b64_data = await asyncio.to_thread(_decode_and_validate_image, image_data_url)

    provider = llm_provider
    selected_model = model
    if provider is None and router is not None:
        try:
            provider, selected_model = router.pick(profile_id=profile_id)
        except Exception:  # noqa: BLE001
            provider = None

    if provider is None or not hasattr(provider, "complete"):
        return {
            "mode": "booking_image",
            "needs_manual_text": True,
            "booking": None,
            "lock_text": "",
            "message": "当前模型暂不支持直接识图，可在下方粘贴订单短信或补填车次/酒店信息后一键锁定。",
        }

    prompt_text = (
        "请从这张旅行订单截图（12306高铁、航班机票或酒店预订页面）中提取核心预订字段，"
        "严格只输出一个 JSON 对象，字段如下：\n"
        '{"kind":"rail|flight|stay|unknown","train_code":"","flight_no":"","from_station":"",'
        '"to_station":"","start_time":"HH:MM","arrive_time":"HH:MM","travel_date":"YYYY-MM-DD",'
        '"seat":"","hotel_name":"","checkin_date":"YYYY-MM-DD","raw_text":"提取到的一行订单摘要"}'
    )
    provider_name = str(getattr(provider, "name", "") or "")
    if provider_name == "ollama":
        messages = [{"role": "user", "content": prompt_text, "images": [b64_data]}]
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/{fmt};base64,{b64_data}"}},
                ],
            }
        ]

    try:
        response = await asyncio.wait_for(
            provider.complete(
                messages,
                model=selected_model or "default",
                temperature=0.0,
                max_tokens=500,
            ),
            timeout=15.0,
        )
        content = ""
        if hasattr(response, "message") and isinstance(response.message, dict):
            content = str(response.message.get("content") or "")
        elif isinstance(response, dict):
            content = str(response.get("content") or "")
        extracted = _extract_json_block(content)
        if extracted:
            booking, lock_text = _normalize_vision_booking(extracted)
            if booking is not None and lock_text:
                return {
                    "mode": "booking_image",
                    "needs_manual_text": False,
                    "booking": booking,
                    "lock_text": lock_text,
                    "message": "已从订单截图识别关键信息，确认后可一键锁定到行程。",
                }
    except Exception as exc:  # noqa: BLE001
        log.debug(
            "Booking screenshot vision parse fallback: %s: %s",
            type(exc).__name__,
            redact_credentials(str(exc))[:200],
        )

    return {
        "mode": "booking_image",
        "needs_manual_text": True,
        "booking": None,
        "lock_text": "",
        "message": "当前模型未识别出完整订单字段，可在下方粘贴短信原文或补填信息后锁定。",
    }
