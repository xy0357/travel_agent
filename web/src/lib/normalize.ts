import type { InspirationRef, Itinerary, SourceKind, SourceRef, TravelDay, TransportLeg } from "../types";
import { placeNavigation, routeNavigation } from "./navigation.ts";
import { toolDisplayLabel } from "./toolLabel.ts";

type JsonObject = Record<string, unknown>;

const SOURCE_LABELS: Record<SourceKind, string> = {
  tool: "工具核验",
  memory: "用户记忆",
  knowledge: "参考资料",
  inference: "规划推导",
};

const objectValue = (value: unknown): JsonObject | null =>
  value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as JsonObject)
    : null;

const arrayValue = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);
const stringValue = (value: unknown, fallback = ""): string =>
  typeof value === "string" ? value : fallback;
const numberValue = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;
const cleanInspirationUrl = (value: unknown): string => {
  if (typeof value !== "string") return "";
  try {
    const parsed = new URL(value);
    const host = parsed.hostname.toLowerCase();
    if (
      parsed.protocol !== "https:" || parsed.username || parsed.password ||
      (parsed.port !== "" && parsed.port !== "443") ||
      !["xiaohongshu.com", "xhslink.com"].some((domain) => host === domain || host.endsWith(`.${domain}`))
    ) return "";
    const path = parsed.pathname.replace(/\/+$/, "") || "/";
    if (path === "/") return "";
    return `https://${host}${path}`;
  } catch {
    return "";
  }
};
const normalizeInspirationRefs = (value: unknown): InspirationRef[] => {
  const refs = arrayValue(value).flatMap((entry) => {
    const raw = objectValue(entry);
    if (!raw) return [];
    const identity = stringValue(raw.identity).trim();
    const noteIdentity = stringValue(raw.note_identity).trim();
    const noteId = stringValue(raw.note_id).trim();
    const validNoteIdentity = /^url-sha256:[a-f0-9]{64}$/.test(noteIdentity);
    const validNoteId = Boolean(noteId) && noteId.length <= 256 && !/[\u0000-\u001f]/.test(noteId);
    const expectedIdentity = validNoteId ? `note:${noteId}` : noteIdentity;
    const url = cleanInspirationUrl(raw.url);
    const title = stringValue(raw.title).trim();
    if (!validNoteIdentity || !identity || identity !== expectedIdentity || !url || !title) return [];
    return [{ identity, title: title.slice(0, 200), url, label: "攻略灵感，仅供参考" as const }];
  });
  return Array.from(new Map(refs.map((reference) => [reference.identity, reference])).values());
};
const routeGeometryValue = (value: unknown): TransportLeg["routeGeometry"] => {
  if (typeof value !== "string") return undefined;
  const points = value.split(";").flatMap((pair) => {
    const [rawLongitude, rawLatitude, ...extra] = pair.split(",");
    if (extra.length || rawLongitude === undefined || rawLatitude === undefined) return [];
    const longitude = Number(rawLongitude);
    const latitude = Number(rawLatitude);
    if (!Number.isFinite(longitude) || !Number.isFinite(latitude) ||
      longitude < -180 || longitude > 180 || latitude < -90 || latitude > 90 ||
      (longitude === 0 && latitude === 0)) return [];
    return [{ longitude, latitude }];
  });
  return points.length >= 2 ? points : undefined;
};

const normalizeSource = (value: unknown): SourceRef => {
  const raw = objectValue(value) ?? {};
  const rawKind = stringValue(raw.kind);
  const kind: SourceKind = ["tool", "memory", "knowledge", "inference"].includes(rawKind)
    ? (rawKind as SourceKind)
    : "inference";
  const tool = stringValue(raw.tool);
  const displayTool = tool.includes("__") ? toolDisplayLabel(tool) : tool;
  const note = stringValue(raw.note);
  const retrievedAt = stringValue(raw.retrieved_at);
  return {
    kind,
    label: displayTool || SOURCE_LABELS[kind],
    confidence: numberValue(raw.confidence),
    detail:
      [note, retrievedAt ? `获取时间 ${retrievedAt}` : ""]
        .filter(Boolean)
        .join(" · ") || SOURCE_LABELS[kind],
  };
};

const timeRange = (value: unknown): [string | undefined, string | undefined] => {
  const slot = stringValue(value).trim();
  const match = slot.match(/^(\d{1,2}:\d{2})\s*(?:-|–|—|~|至)\s*(\d{1,2}:\d{2})$/);
  return match ? [match[1], match[2]] : [slot || undefined, undefined];
};

const answerSummary = (answer: string): string => {
  const line = answer
    .split(/\r?\n/)
    .map((item) => item.replace(/^#{1,6}\s*/, "").trim())
    .find((item) => item && !/^(概览|交通方案|逐日安排|提醒与未确认项)[:：]?$/.test(item));
  if (!line) return "结构化行程已生成，可在各标签页查看执行细节。";
  return line.length > 180 ? `${line.slice(0, 177)}…` : line;
};

/** Convert the backend's strict Itinerary schema into the compact view model. */
export const normalizeAgentItinerary = (value: unknown): Itinerary | null => {
  const raw = objectValue(value);
  if (!raw) return null;

  const request = objectValue(raw.request_summary) ?? {};
  const resolvedPlaces = arrayValue(raw.map_places).map(objectValue).filter((p): p is JsonObject => p !== null);
  const navigationEndpoint = (name: string, id: unknown) => {
    const matches = resolvedPlaces.filter(p => id ? p.id === id : p.name === name);
    const place = matches.length === 1 ? matches[0] : null;
    const point = objectValue(place?.geo);
    return { name, coordinateSystem: stringValue(place?.coordinate_system), geo: { longitude: numberValue(point?.lng) ?? NaN, latitude: numberValue(point?.lat) ?? NaN } };
  };
  const navigationFor = (name: string, ids: unknown) => {
    const selected = resolvedPlaces.filter((p) => arrayValue(ids).includes(p.id));
    const matches = selected.length ? selected : resolvedPlaces.filter(p => p.name === name);
    const place = matches.length === 1 ? matches[0] : null;
    const point = objectValue(place?.geo);
    const longitude = numberValue(point?.lng), latitude = numberValue(point?.lat);
    return placeNavigation(name, stringValue(request.destination), longitude !== undefined && latitude !== undefined ? { longitude, latitude } : undefined, stringValue(place?.coordinate_system));
  };
  const answer = stringValue(raw.answer);
  const destination = stringValue(request.destination, "未命名目的地");
  const rawDays = arrayValue(raw.days);
  const startDate = stringValue(request.start_date) || stringValue(objectValue(rawDays[0])?.date);
  const endDate = stringValue(request.end_date) || stringValue(objectValue(rawDays[rawDays.length - 1])?.date);
  const sourcePool: SourceRef[] = [];
  const rememberSource = (source: SourceRef): SourceRef => {
    sourcePool.push(source);
    return source;
  };

  const transport: TransportLeg[] = arrayValue(raw.transport).flatMap((entry) => {
    const item = objectValue(entry);
    if (!item) return [];
    const routeSteps = arrayValue(item.route_steps)
      .map(objectValue)
      .filter((step): step is JsonObject => Boolean(step));
    const alternatives = arrayValue(item.alternatives)
      .map(objectValue)
      .filter((step): step is JsonObject => Boolean(step));
    routeSteps.forEach((step) => rememberSource(normalizeSource(step.source)));
    const normalizedAlternatives = alternatives.map((step) => {
      const alternativeSource = rememberSource(normalizeSource(step.source));
      const alternativeDuration = numberValue(step.duration_min);
      const alternativeCost = numberValue(step.fare_cny);
      const alternativeMode = stringValue(step.mode, "待确认交通方式");
      return {
        from: stringValue(step.from_name, "待确认起点"),
        to: stringValue(step.to_name, "待确认终点"),
        mode: ({ transit: "公共交通", walking: "步行", driving: "驾车", cycling: "骑行", taxi: "出租车", train: "铁路" } as Record<string, string>)[alternativeMode] ?? alternativeMode,
        routeName: stringValue(step.route_name) || undefined,
        duration: alternativeDuration === undefined ? undefined : `约 ${alternativeDuration} 分钟`,
        cost: alternativeCost !== undefined && alternativeCost >= 0 ? alternativeCost : undefined,
        instruction: stringValue(step.instruction),
        source: alternativeSource,
      };
    });
    const instructions = routeSteps.map((step) => stringValue(step.instruction)).filter(Boolean);
    const rawSourceObj = objectValue(item.source);
    const sourceCallId = stringValue(rawSourceObj?.evidence_id) || undefined;
    const sourceTool = stringValue(rawSourceObj?.tool) || undefined;
    const source = rememberSource(normalizeSource(item.source));
    const duration = numberValue(item.duration_min);
    const fares = routeSteps.map((step) => numberValue(step.fare_cny));
    const knownFares = fares.filter((fare): fare is number => fare !== undefined && fare >= 0);
    const routeFare = numberValue(item.fare_cny);
    const knownCost = routeFare ?? knownFares.reduce((total, fare) => total + fare, 0);
    const completeFare = routeFare !== undefined || (fares.length > 0 && knownFares.length === fares.length);
    return [
      {
        status: item.status === "self_arranged" ? "self_arranged" as const : undefined,
        availableWindow: stringValue(item.departure_window) || undefined,
        arrivalDeadline: stringValue(item.arrival_deadline) || undefined,
        recommendedMode: stringValue(item.recommended_mode) || undefined,
        from: stringValue(item.from_name, "待确认起点"),
        navigationUrl: routeNavigation(navigationEndpoint(stringValue(item.from_name), item.from_place_id), navigationEndpoint(stringValue(item.to_name), item.to_place_id), stringValue(item.mode)) ?? navigationFor(stringValue(item.to_name), [item.to_place_id]),
        to: stringValue(item.to_name, "待确认终点"),
        mode: item.status === "self_arranged" ? "自行衔接" : ({ transit: "公共交通", walking: "步行", driving: "驾车", cycling: "骑行" } as Record<string, string>)[stringValue(item.mode)] ?? stringValue(item.mode, "待确认交通方式"),
        duration: item.status === "self_arranged" ? "耗时由出行者确认" : duration === undefined ? "耗时待确认" : `约 ${duration} 分钟`,
        detail:
          [stringValue(item.summary), ...instructions].filter(Boolean).join("；") ||
          "请在出发前复核实时路线。",
        routeGeometry: routeGeometryValue(item.route_geometry),
        coordinateSystem: item.coordinate_system === "WGS84" ? "WGS84" : "GCJ-02",
        dayIndex: numberValue(item.day_index),
        cost: completeFare ? knownCost : undefined,
        knownCost: knownFares.length ? knownCost : undefined,
        costStatus: completeFare ? "complete" : knownFares.length ? "partial" : "unknown",
        fareSources: routeSteps.filter((step) => {
          const fare = numberValue(step.fare_cny);
          return fare !== undefined && fare >= 0;
        }).map((step) => normalizeSource(step.source)),
        alternatives: normalizedAlternatives,
        source,
        ...(sourceCallId ? { sourceCallId } : {}),
        ...(sourceTool ? { sourceTool } : {}),
      },
    ];
  });

  const days: TravelDay[] = rawDays.flatMap((entry, index) => {
    const day = objectValue(entry);
    if (!day) return [];
    const weather = objectValue(day.weather);
    const weatherSource = weather
      ? rememberSource(normalizeSource(weather.source))
      : normalizeSource(null);
    const items = arrayValue(day.items).flatMap((itemValue) => {
      const item = objectValue(itemValue);
      if (!item) return [];
      const [start, end] = timeRange(item.time_slot);
      const rawSource = objectValue(item.source) ?? {};
      const locked = item.fixed_time === true || (rawSource.kind === "tool" && Boolean(rawSource.evidence_id)
        && /rail__get-tickets|booking|appointment|reservation/i.test(stringValue(rawSource.tool)));
      const hour = Number.parseInt(start?.split(":")[0] ?? "", 10);
      const period = Number.isFinite(hour) ? (hour < 12 ? "上午" : hour < 18 ? "下午" : "晚上") : "时间自选";
      const duration = numberValue(item.duration_min);
      const rawSourceObj = objectValue(item.source);
    const sourceCallId = stringValue(rawSourceObj?.evidence_id) || undefined;
    const sourceTool = stringValue(rawSourceObj?.tool) || undefined;
    const source = rememberSource(normalizeSource(item.source));
      const geo = objectValue(item.geo);
      const longitude = numberValue(geo?.lng);
      const latitude = numberValue(geo?.lat);
      const hasValidGeo =
        longitude !== undefined &&
        latitude !== undefined &&
        longitude >= -180 && longitude <= 180 &&
        latitude >= -90 && latitude <= 90 &&
        (longitude !== 0 || latitude !== 0);
      return [
        {
          title: stringValue(item.title, "未命名活动"),
          kind: stringValue(item.kind) || undefined,
          fixedTime: item.fixed_time === true || undefined,
          navigationUrl: navigationFor(stringValue(item.title), item.place_ids),
          start: locked ? start : `建议${period}`,
          end: locked ? end : (duration ? `约${duration}分钟` : "时长自定"),
          location: stringValue(item.location) || (
            hasValidGeo ? `坐标 ${longitude.toFixed(4)}, ${latitude.toFixed(4)}` : undefined
          ),
          geo: hasValidGeo ? { latitude, longitude } : undefined,
          description:
            stringValue(item.tips) || `活动类型：${stringValue(item.kind, "行程活动")}`,
          source,
          ...(sourceCallId ? { sourceCallId } : {}),
          ...(sourceTool ? { sourceTool } : {}),
        },
      ];
    });
    const tempMin = weather ? numberValue(weather.temp_min) : undefined;
    const tempMax = weather ? numberValue(weather.temp_max) : undefined;
    const temperature =
      tempMin === undefined && tempMax === undefined
        ? "温度待确认"
        : `${tempMin ?? "?"}–${tempMax ?? "?"}°C`;
    const titles = items
      .slice(0, 2)
      .map((item) => item.title)
      .join(" · ");
    return [
      {
        date: stringValue(day.date, `Day ${index + 1}`),
        label: `第 ${index + 1} 天${titles ? ` · ${titles}` : ""}`,
        weather: weather ? stringValue(weather.text, "天气待查询，可自行查询") : "天气待查询，可自行查询",
        weatherPending: !weather || !stringValue(weather.text).trim() || /待确认|待核验|待查询/.test(stringValue(weather.text)),
        weatherRetrievedAt: stringValue(objectValue(weather?.source)?.retrieved_at) || undefined,
        weatherPlaceId: stringValue(weather?.place_id) || undefined,
        temperature,
        items,
        source: weatherSource,
      },
    ];
  });

  const estimate = objectValue(raw.budget_estimate);
  const estimatedCost = numberValue(estimate?.total_cny) ?? null;
  const requestedBudget = numberValue(request.budget_cny) ?? null;
  const inspirationRefs = normalizeInspirationRefs(raw.inspiration_refs);
  const budgetProofs = arrayValue(raw.advisories).map(objectValue).filter((row) => row?.code === "budget_line_provenance");
  const budgetBreakdown = arrayValue(estimate?.breakdown).flatMap((entry, index) => {
    const item = objectValue(entry);
    const amount = numberValue(item?.amount_cny);
    if (!item) return [];
    const id = stringValue(item.id);
    const proof = budgetProofs.find((p) => p && (id ? p.line_id === id : !p.line_id && p.line_index === index)
      && p.item === item.item && p.amount_cny === item.amount_cny);
    const status = stringValue(proof?.status);
    return [{ id: id || undefined, label: stringValue(item.item, "未命名项目"), value: amount ?? null,
      provenanceStatus: (["verified", "planning_estimate", "user_provided"].includes(status) ? status : "unknown") as "verified" | "planning_estimate" | "user_provided" | "unknown",
      calculation: stringValue(proof?.calculation) || undefined, basis: stringValue(proof?.basis) || undefined,
      appliesTo: stringValue(proof?.applies_to) || undefined, unitPrice: numberValue(proof?.unit_price_cny),
      quantity: numberValue(proof?.quantity), unit: stringValue(proof?.unit) || undefined,
      provenanceMessage: stringValue(proof?.message) || "来源与计算依据待补充。",
      sources: arrayValue(proof?.sources).flatMap(value => {
        const source = objectValue(value); if (!source) return [];
        const url = stringValue(source.source_url);
        const evidenceId = stringValue(source.evidence_id);
        return [{ tool: stringValue(source.tool) || undefined, label: stringValue(source.note, "来源记录"),
          fetchedAt: stringValue(source.retrieved_at) || undefined,
          ...(evidenceId ? { evidenceId } : {}),
          url: /^https?:\/\/[^\s]+$/.test(url) ? url : undefined }];
      }),
    }];
  });
  const sources = Array.from(
    new Map(
      sourcePool.map((source) => [
        `${source.kind}|${source.label}|${source.detail ?? ""}`,
        source,
      ]),
    ).values(),
  );

  return {
    title: stringValue(raw.custom_title).trim() || stringValue(raw.title).trim() || `${destination}${days.length ? `${days.length}日` : ""}行程`,
    destination,
    dateRange: [startDate, endDate].filter(Boolean).join(" — ") || "日期待确认",
    travelers: numberValue(request.travelers) ?? null,
    budget: requestedBudget,
    estimatedCost,
    budgetBreakdown,
    summary: answerSummary(answer),
    transport,
    manualTransfers: arrayValue(raw.advisories).flatMap(value => {
      const note = objectValue(value);
      if (!note || note.code !== "local_transfer_manual_arrangement" || note.managed_by !== "manual_transfer_fallback") return [];
      const current = arrayValue(raw.transport_coverage).map(objectValue).find(row => row && row.id === note.leg_id
        && row.status === "pending" && row.from_name === note.from_name && row.to_name === note.to_name && row.date === note.date);
      if (!current) return [];
      return [{ id: stringValue(note.leg_id), date: stringValue(note.date), from: stringValue(note.from_name),
        to: stringValue(note.to_name), recommendedMode: stringValue(note.recommended_mode, "方式待确认"),
        arrivalDeadline: stringValue(note.arrival_deadline) || undefined, message: stringValue(note.message) }];
    }),
    hotelSearch: (() => {
      const state = objectValue(raw.hotel_search);
      if (!state) return undefined;
      return { status: stringValue(state.status), area: stringValue(state.area), fetchedAt: stringValue(state.fetched_at), selectedId: stringValue(state.selected_id), checkIn: stringValue(state.check_in), checkOut: stringValue(state.check_out), rooms: numberValue(state.rooms) ?? null, nights: numberValue(state.nights) ?? null, adultsPerRoom: numberValue(state.adults_per_room) ?? null, notes: arrayValue(state.notes).map(v => stringValue(v)), offers: arrayValue(state.offers).flatMap(v => {
        const offer = objectValue(v), quote = objectValue(offer?.quote);
        if (!offer || !quote) return [];
        return [{ id: stringValue(offer.id), name: stringValue(offer.name), address: stringValue(offer.address), roomName: stringValue(offer.room_name), distance: numberValue(offer.distance_km) ?? null, perNight: numberValue(quote.amount) ?? null, total: numberValue(offer.total_reference) ?? null, breakfast: stringValue(offer.breakfast), cancellation: stringValue(offer.cancellation) }];
      }) };
    })(),
    attractionRules: arrayValue(raw.attraction_rules).flatMap(v => {
      const rule = objectValue(v);
      if (!rule) return [];
      const url = stringValue(rule.source_url);
      return [{ name: stringValue(rule.name), status: stringValue(rule.status), note: stringValue(rule.note), sourceUrl: /^https:\/\/[^\s]+$/.test(url) ? url : "", checkedAt: stringValue(rule.checked_at) }];
    }),
    days,
    inspirationRefs,
    advisories: arrayValue(raw.advisories).map((item) => stringValue(objectValue(item)?.message)).filter(Boolean),
    unconfirmed: arrayValue(raw.unconfirmed).map((item) => stringValue(item)).filter(Boolean),
    sources,
    mapPlaces: arrayValue(raw.map_places).flatMap((value) => {
      const place = objectValue(value);
      const geo = objectValue(place?.geo);
      const longitude = numberValue(geo?.lng);
      const latitude = numberValue(geo?.lat);
      if (!place || longitude === undefined || latitude === undefined || Math.abs(longitude) > 180 || Math.abs(latitude) > 90 || (longitude === 0 && latitude === 0)) return [];
      return [{ id: stringValue(place.id), name: stringValue(place.name), geo: { longitude, latitude }, coordinateSystem: place.coordinate_system === "WGS84" ? "WGS84" as const : "GCJ-02" as const, dayIndexes: arrayValue(place.day_indexes).filter((value): value is number => typeof value === "number" && Number.isInteger(value) && value >= 0) }];
    }),
    mapPending: arrayValue(raw.map_pending).map((value) => stringValue(value)).filter(Boolean),
    placeCoverage: Array.isArray(raw.place_coverage) ? raw.place_coverage.flatMap((value) => {
      const place = objectValue(value);
      if (!place || !stringValue(place.name) || !["pending", "verified"].includes(stringValue(place.status))) return [];
      return [{ name: stringValue(place.name), parentName: stringValue(place.parent_name) || undefined,
        status: place.status as "pending" | "verified", placeId: stringValue(place.place_id) || undefined,
        dayIndexes: arrayValue(place.day_indexes).filter((value): value is number => typeof value === "number" && Number.isInteger(value) && value >= 0),
        required: place.required === true }];
    }) : undefined,
    transportCoverage: Array.isArray(raw.transport_coverage) ? raw.transport_coverage.flatMap((value) => {
      const leg = objectValue(value);
      const status = stringValue(leg?.status);
      if (!leg || !["pending", "verified", "failed", "deferred", "not_required", "self_arranged"].includes(status)) return [];
      return [{ id: stringValue(leg.id), dayIndex: numberValue(leg.day_index) ?? 0,
        date: stringValue(leg.date) || undefined,
        kind: ["local", "arrival", "departure", "intercity"].includes(stringValue(leg.kind)) ? leg.kind as "local" | "arrival" | "departure" | "intercity" : undefined,
        mode: stringValue(leg.mode) || undefined,
        from: stringValue(leg.from_name), to: stringValue(leg.to_name), status: status as "pending" | "verified" | "failed" | "deferred" | "not_required" | "self_arranged", reason: stringValue(leg.reason) || undefined, availableWindow: stringValue(leg.departure_window) || undefined, arrivalDeadline: stringValue(leg.arrival_deadline) || undefined }];
    }) : undefined,
  };
};
