"""跨 MCP 工具与本地工具共享的数据结构。"""

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

WALKING_ACTIVITY_KINDS = frozenset({"walk", "walking", "步行"})


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """对模型与执行层统一的工具描述。"""

    external_name: str
    kind: Literal["native", "mcp"]
    namespace: str
    real_name: str
    description: str
    parameters: dict[str, Any]
    side_effect: Literal["none", "read", "write"] = "none"
    idempotent: bool = True
    requires_approval: bool = False
    timeout_s: float = 20.0
    cacheable: bool = False
    cache_ttl_s: int = 0
    max_result_chars: int = 8_000
    capability: str = ""
    costly: bool = False


class ToolResult(BaseModel):
    """统一工具结果信封，成功和失败都使用同一结构。"""

    ok: bool
    tool: str
    data: dict[str, Any] | list[Any] | str | None = None
    error: dict[str, Any] | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    hint: str | None = None


class Source(BaseModel):
    """行程事实的来源声明。"""

    kind: Literal["tool", "memory", "knowledge", "inference"]
    tool: str | None = None
    retrieved_at: str | None = None
    confidence: float = 0.7
    note: str | None = None
    evidence_id: str | None = None


class Geo(BaseModel):
    lng: float
    lat: float


class MapPlace(BaseModel):
    """A system-resolved place, independent of the generated activity title."""

    id: str
    name: str
    query_name: str | None = None
    geo: Geo
    coordinate_system: Literal["GCJ-02", "WGS84"] = "GCJ-02"
    poi_id: str | None = None
    day_indexes: list[int] = Field(default_factory=list)
    source: Source


class PlaceCoverage(BaseModel):
    """System-rebuilt POI identities; parent labels describe naming context only."""

    name: str
    parent_name: str | None = None
    status: Literal["verified", "pending"] = "pending"
    place_id: str | None = None
    day_indexes: list[int] = Field(default_factory=list)
    required: bool = False


class TransportStep(BaseModel):
    """A sourced, executable leg within a primary or fallback route."""

    time_window: str | None = Field(
        default=None,
        description="建议执行时间或出发窗口，例如 08:30-09:00",
    )
    mode: str = Field(description="本段交通方式，例如 walk/transit/taxi/train")
    from_name: str = Field(description="本段明确的上车点或起点")
    to_name: str = Field(description="本段明确的下车点或终点")
    route_name: str | None = Field(
        default=None,
        description="已核验的线路、车次或道路名称；未核验时填 null",
    )
    duration_min: int | None = None
    walk_min: int | None = None
    fare_cny: float | None = None
    instruction: str = Field(
        description="可直接执行的乘车、换乘、步行或核验说明"
    )
    source: Source


class TransportItem(BaseModel):
    status: Literal["pending", "verified", "self_arranged"] = "pending"
    arrival_deadline: str | None = Field(default=None, description="自行衔接的到达截止 HH:MM；回站至少早于真实发车10分钟")
    recommended_mode: str | None = Field(default=None, description="未核验的方式建议，不代表路线事实")
    window_scope: Literal["transfer", "shared_activity"] = "transfer"
    leg_id: str | None = Field(
        default=None,
        description="有向路线段稳定标识；旧记录允许缺省",
    )
    from_place_id: str | None = Field(default=None, description="路线起点 MapPlace.id")
    to_place_id: str | None = Field(default=None, description="路线终点 MapPlace.id")
    mode: str = "drive"
    from_name: str = ""
    to_name: str = ""
    duration_min: int | None = None
    distance_km: float | None = None
    fare_cny: float | None = None
    summary: str = ""
    route_geometry: str | None = Field(
        default=None,
        description="高德路线结果中验证通过的地图折线，紧凑格式 lng,lat;lng,lat；由系统填充",
    )
    coordinate_system: Literal["GCJ-02", "WGS84"] = "GCJ-02"
    day_index: int | None = None
    departure_window: str | None = Field(
        default=None,
        description="结合日程给出的建议出发时间窗口，例如 08:30-09:00；未知时填 null",
    )
    route_steps: list[TransportStep] = Field(
        default_factory=list,
        description=(
            "主方案的 JSON 对象数组，不得编码成字符串；"
            "每一步单独填写 mode/from_name/to_name/instruction/source"
        ),
    )
    alternatives: list[TransportStep] = Field(
        default_factory=list,
        description="常规交通的备选步骤；status=self_arranged时必须为空数组[]，方式建议只放recommended_mode",
    )
    source: Source

    @model_validator(mode="after")
    def validate_self_arranged(self) -> "TransportItem":
        if self.status != "self_arranged":
            return self
        from agent.itinerary.schedule import _is_intercity_mode
        from agent.itinerary.time_slots import parse_time_range

        if self.route_steps or self.alternatives:
            raise ValueError("self_arranged的route_steps和alternatives必须同时为[]；仅在recommended_mode填写未核验方式建议")
        if (_is_intercity_mode(self.mode)
                or self.source.kind == "tool" or self.source.evidence_id
                or not self.from_name.strip() or not self.to_name.strip()
                or not parse_time_range(self.departure_window or "")
                or any(value is not None for value in (self.duration_min, self.distance_km, self.fare_cny, self.route_geometry))
                ):
            raise ValueError("self_arranged requires local named endpoints and an available window, without verified route facts")
        return self


class Weather(BaseModel):
    text: str = ""
    temp_min: float | None = None
    temp_max: float | None = None
    alerts: list[str] = Field(default_factory=list)
    source: Source


class TransportCoverage(BaseModel):
    """System-owned ledger; an unlocated leg remains visible and resumable."""

    id: str
    day_index: int
    date: str
    from_name: str
    to_name: str
    mode: str = "transit"
    kind: Literal["local", "arrival", "departure", "intercity"] = "local"
    status: Literal["pending", "verified", "failed", "deferred", "not_required", "self_arranged"] = "pending"
    departure_window: str | None = None
    arrival_deadline: str | None = None
    recommended_mode: str | None = None
    window_scope: Literal["transfer", "shared_activity"] = "transfer"
    reason: str | None = None
    evidence_id: str | None = None


class WalkingSegment(BaseModel):
    """One selected route or explicitly missing daily walking requirement."""

    id: str
    day_index: int
    scope: Literal["transfer", "scenic", "station_internal", "lodging_meal", "place_location"]
    from_name: str
    to_name: str | None = None
    status: Literal["verified", "pending"]
    distance_m: int | None = Field(default=None, ge=0)
    evidence_id: str | None = None
    route_index: int | None = Field(default=None, ge=0)
    reason: str | None = None


class DailyWalkingCoverage(BaseModel):
    """System-owned daily walking distance and unresolved segment ledger."""

    day_index: int
    date: str
    limit_m: float = Field(ge=0)
    known_distance_m: int = Field(ge=0)
    status: Literal["within_limit", "exceeded", "pending"]
    segments: list[WalkingSegment] = Field(default_factory=list)
    missing_segment_ids: list[str] = Field(default_factory=list)


class DayItem(BaseModel):
    transfer_status: Literal["self_arranged"] | None = None
    time_slot: str = Field(
        default="",
        description="用于可行性估算的同日建议窗口 HH:MM-HH:MM；普通活动可顺延，只有真实班次、预约或用户指定时刻固定",
    )
    title: str = Field(..., min_length=1, description="活动标题，不能为空")
    kind: str = "attraction"
    duration_min: int | None = Field(
        default=None,
        description="普通活动的大致停留分钟数，例如90；真实交通保留工具历时；系统为弹性活动推算建议排期",
    )
    geo: Geo | None = None
    place_ids: list[str] = Field(default_factory=list, description="系统关联的已核验地点 ID")
    fixed_time: bool = Field(
        default=False,
        description="用户明确锁定或已确认预约/班次的时间；校验建议不得移动",
    )
    tips: str | None = None
    source: Source

    @field_validator("kind")
    @classmethod
    def normalize_walking_transfer(cls, value: str) -> str:
        return "transport" if value.strip().casefold() in WALKING_ACTIVITY_KINDS else value

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("活动标题不能为空")
        return value


class Day(BaseModel):
    date: str
    weather: Weather | None = None
    items: list[DayItem] = Field(
        default_factory=list,
        description="当日活动的 JSON 对象数组，不得编码成字符串",
    )


class RequestSummary(BaseModel):
    origin: str | None = None
    destination: str = ""
    start_date: str | None = None
    end_date: str | None = None
    travelers: int | None = None
    budget_cny: float | None = None
    preferences: list[str] = Field(default_factory=list)
    room_count: int | None = Field(default=None, ge=1, le=10)


class BudgetLine(BaseModel):
    item: str
    amount_cny: float | None = Field(default=None, allow_inf_nan=False)
    id: str | None = None
    unit_price_cny: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    quantity: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    unit: str | None = None
    basis: str | None = Field(default=None, description="估算单价与数量的依据；不能把模型假设写成实际报价")
    product_id: str | None = None
    applies_to: str | None = None
    category: Annotated[
        Literal[
            "lodging", "rail", "flight", "local_transit", "ticket", "meal", "reserve", "other"
        ]
        | None,
        SkipJsonSchema(),
    ] = None

    @model_serializer(mode="wrap")
    def compact_details(self, handler):
        data = handler(self)
        return {key: value for key, value in data.items() if key in {"item", "amount_cny"} or value is not None}


class BudgetEstimate(BaseModel):
    total_cny: float = Field(..., allow_inf_nan=False)
    breakdown: list[BudgetLine] = Field(default_factory=list)
    unpriced_count: int = Field(default=0, ge=0)

    @model_serializer(mode="wrap")
    def compact_counts(self, handler):
        data = handler(self)
        if not self.unpriced_count:
            data.pop("unpriced_count", None)
        return data


class TravelQuote(BaseModel):
    """A sourced price or explicit unknown, kept separate from legacy estimates."""

    category: Literal["flight", "hotel", "attraction", "rail", "ground"]
    status: Literal["exact", "range", "unknown"]
    currency: str = "CNY"
    amount: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    unit: Literal["person", "room_night", "night", "trip", "ticket", "vehicle"] | None = None
    quantity: float | None = None
    travel_date: str | None = None
    return_date: str | None = None
    fetched_at: str
    valid_until: str | None = None
    tax_included: bool | None = None
    provider_id: str
    product_id: str | None = None
    product_name: str | None = None
    source_url: str | None = None
    evidence_id: str | None = None
    stale: bool = False
    note: str | None = None

    @field_validator("fetched_at", "valid_until")
    @classmethod
    def timestamps_must_include_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as error:
            raise ValueError("quote timestamps must be ISO-8601") from error
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("quote timestamps must include a timezone")
        return parsed.isoformat()

    @field_validator("travel_date", "return_date")
    @classmethod
    def travel_dates_must_be_iso(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError as error:
            raise ValueError("travel dates must be ISO dates") from error

    @field_validator("currency")
    @classmethod
    def currency_must_be_uppercase_code(cls, value: str) -> str:
        if len(value) != 3 or not value.isascii() or not value.isalpha():
            raise ValueError("currency must be a three-letter currency code")
        return value.upper()

    @model_validator(mode="after")
    def validate_quote_shape(self) -> "TravelQuote":
        compatible_units = {
            "flight": {"person", "trip"},
            "hotel": {"room_night", "night"},
            "attraction": {"person", "ticket"},
            "rail": {"person", "ticket", "trip"},
            "ground": {"person", "ticket", "trip", "vehicle"},
        }
        if len(self.currency) != 3 or not self.currency.isalpha():
            raise ValueError("currency must be a three-letter currency code")
        if not self.provider_id.strip():
            raise ValueError("provider_id is required")
        if self.quantity is not None and self.quantity <= 0:
            raise ValueError("quantity must be positive")
        if self.return_date and self.travel_date and self.return_date < self.travel_date:
            raise ValueError("return_date cannot be before travel_date")
        if any(
            value is not None and not math.isfinite(value)
            for value in (self.amount, self.minimum, self.maximum, self.quantity)
        ):
            raise ValueError("quote numeric values must be finite")
        if self.status == "exact":
            if self.amount is None or self.amount < 0:
                raise ValueError("exact quotes require a non-negative amount")
            if self.minimum is not None or self.maximum is not None:
                raise ValueError("exact quotes cannot also contain a range")
        elif self.status == "range":
            if (
                self.minimum is None or self.maximum is None
                or self.minimum < 0 or self.maximum < self.minimum
                or self.amount is not None
            ):
                raise ValueError("range quotes require ordered non-negative bounds and no exact amount")
        elif any(value is not None for value in (self.amount, self.minimum, self.maximum)):
            raise ValueError("unknown quotes cannot contain a price")
        if self.status != "unknown" and not (self.source_url or self.evidence_id):
            raise ValueError("priced quotes require a source URL or evidence ID")
        if self.status != "unknown" and self.unit not in compatible_units[self.category]:
            raise ValueError("quote unit is not compatible with its category")
        return self


class InspirationRef(BaseModel):
    """A system-bound, non-factual link to a successfully read travel note."""

    identity: str
    note_id: str | None = None
    note_identity: str
    evidence_id: str | None = None
    title: str
    url: str
    label: Literal["攻略灵感，仅供参考"] = "攻略灵感，仅供参考"


class Itinerary(BaseModel):
    """最终输出的结构化旅行行程。"""

    answer: str = Field(description="面向用户的自然语言行程说明")
    request_summary: RequestSummary
    transport: list[TransportItem] = Field(
        default_factory=list,
        description="主要交通段的 JSON 对象数组，不得编码成字符串",
    )
    transport_coverage: list[TransportCoverage] = Field(default_factory=list, description="由系统维护的完整交通需求和查询状态")
    walking_coverage: list[DailyWalkingCoverage] = Field(default_factory=list, description="由系统按当前路线证据重建的逐日步行账本")
    advisories: list[dict[str, Any]] = Field(default_factory=list, description="由系统重新计算的行程提示")
    days: list[Day] = Field(default_factory=list)
    map_places: list[MapPlace] = Field(default_factory=list, description="由系统根据地点证据填写")
    map_pending: list[str] = Field(default_factory=list, description="尚未核验的具体地点名称")
    place_coverage: list[PlaceCoverage] = Field(default_factory=list, description="由系统按当前地点证据、活动和用户点名地点重新生成；父子名称不证明地理包含关系")
    travel_quotes: list[TravelQuote] = Field(default_factory=list, description="由系统从带来源的报价结果填充")
    hotel_search: dict[str, Any] | None = None
    attraction_rules: list[dict[str, Any]] = Field(default_factory=list)
    rail_revalidation: list[dict[str, Any]] = Field(default_factory=list)
    inspiration_refs: list[InspirationRef] = Field(
        default_factory=list,
        description="由系统根据已匹配的笔记搜索和正文证据生成；仅供攻略灵感参考",
    )
    budget_estimate: BudgetEstimate | None = None
    stay_anchors: Annotated[
        list[dict[str, Any]],
        SkipJsonSchema(),
    ] = Field(
        default_factory=list,
        description="由系统在剥离过夜住宿活动时保留的住宿锚点元数据",
    )
    unconfirmed: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)

    @field_validator("follow_up_questions")
    @classmethod
    def limit_follow_up_questions(cls, value: list[str]) -> list[str]:
        """限制追问数量，避免模型一次把缺失信息全部抛回给用户。"""

        return value[:2]

    @model_serializer(mode="wrap")
    def compact_stay_anchors(self, handler):
        data = handler(self)
        if not self.stay_anchors:
            data.pop("stay_anchors", None)
        return data
