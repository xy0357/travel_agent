const toolGroupLabels: Record<string, string> = {
  data: "旅行资料服务",
  fixture: "离线测试工具",
  local: "本地处理",
  open_meteo: "天气资料服务",
  osm: "地图路线服务",
  rail: "铁路班次查询",
  rednote: "小红书资料",
  rollinggo: "住宿资料服务",
};

const toolOperationLabels: Record<string, string> = {
  "data__amap_geocode": "查询地点",
  "data__amap_poi_search": "检索城市景点地标",
  "data__amap_route": "查询路线",
  "data__flight_quotes": "查询航班",
  "data__hotel_quotes": "查询住宿报价",
  "data__attraction_quotes": "查询景点报价",
  "data__guide_search": "搜索公开旅游攻略",
  "data__flyai_flights": "飞猪实时查机票",
  "data__flyai_hotels": "飞猪实时查酒店",
  "data__flyai_poi": "飞猪检索景区",
  "data__diandian_ask": "向点点了解攻略",
  "local__calculate": "计算行程数据",
  "local__date_math": "计算日期",
  "local__mediate_group": "协调同行诉求",
  "local__read_artifact": "读取本地资料",
  "local__revise_answer": "修订行程",
  "local__submit_answer": "提交行程",
  "local__validate_itinerary": "校验行程",
  "open_meteo__geocoding": "查询天气地点",
  "open_meteo__gfs_forecast": "查询天气预报",
  "open_meteo__weather_archive": "查询历史天气",
  "open_meteo__weather_forecast": "查询天气预报",
  "osm__distance_matrix": "计算地点间距离",
  "osm__geocode": "查询地图地点",
  "osm__optimize_trip": "整理地点顺序",
  "osm__route_details": "查询路线详情",
  "osm__routeDistance": "查询路线距离",
  "osm__search_places": "搜索地图地点",
  "rail__get-tickets": "查询铁路班次",
  "rednote__get_note_content": "读取笔记正文",
  "rednote__search_notes": "搜索攻略",
  "rollinggo__getHotelDetail": "读取住宿详情",
  "rollinggo__searchHotels": "搜索住宿",
};

export function toolDisplayLabel(tool?: string | null): string | undefined {
  if (!tool) return undefined;
  const operationLabel = toolOperationLabels[tool];
  if (operationLabel) return operationLabel;
  const separator = tool.indexOf("__");
  if (separator < 0) return "运行步骤";
  return toolGroupLabels[tool.slice(0, separator)] ?? "资料服务";
}

export function toolResultLabels(
  events: readonly { kind?: string; status?: string; tool?: string }[],
  status: "success" | "error",
): string[] {
  return [
    ...new Set(
      events
        .filter((event) => event.kind === "tool_result" && event.status === status)
        .map((event) => toolDisplayLabel(event.tool))
        .filter((label): label is string => Boolean(label)),
    ),
  ];
}

export interface ToolSpeakerPersona {
  name: string;
  role: string;
  badgeTone: "blue" | "slate" | "amber" | "purple";
}

export function toolSpeakerPersona(tool?: string | null): ToolSpeakerPersona {
  if (!tool) return { name: "资料服务", role: "外部工具", badgeTone: "slate" };
  if (tool.startsWith("rail__")) return { name: "12306", role: "铁路班次", badgeTone: "blue" };
  if (tool.startsWith("data__amap_") || tool.startsWith("osm__")) {
    return { name: "高德地图", role: "定位与路线", badgeTone: "blue" };
  }
  if (tool.startsWith("rednote__")) return { name: "小红书", role: "攻略笔记", badgeTone: "amber" };
  if (tool === "data__guide_search") return { name: "攻略搜索", role: "公开攻略", badgeTone: "blue" };
  if (tool.startsWith("data__flyai_")) return { name: "飞猪旅行", role: "机票与酒店", badgeTone: "amber" };
  if (tool.startsWith("data__diandian_")) return { name: "点点", role: "本地攻略", badgeTone: "purple" };
  if (tool.startsWith("open_meteo__")) return { name: "气象", role: "天气预报", badgeTone: "slate" };
  if (tool.startsWith("data__flight_")) return { name: "航班查询", role: "航空票价", badgeTone: "slate" };
  if (tool.startsWith("rollinggo__") || tool.startsWith("data__hotel_")) {
    return { name: "住宿查询", role: "酒店报价", badgeTone: "slate" };
  }
  if (tool === "local__mediate_group") {
    return { name: "同行协调", role: "诉求调解", badgeTone: "purple" };
  }
  if (["local__validate_itinerary", "local__submit_answer", "local__revise_answer"].includes(tool)) {
    return { name: "校验器", role: "核验把关", badgeTone: "purple" };
  }
  return { name: "资料服务", role: "外部工具", badgeTone: "slate" };
}

/** Replace raw backend progress labels (e.g. `正在调用工具: data__diandian_ask`) with persona labels. */
export function humanizeProgressLabel(label?: string | null, activeTool?: string | null): string | undefined {
  const text = label?.trim();
  if (!text && !activeTool) return undefined;
  const rawMatch = text?.match(/^正在(?:调用工具|处理工具结果)[:：]\s*([a-z0-9_]+__[a-z0-9_-]+)$/i);
  const candidateTool = rawMatch?.[1] ?? (activeTool && text && text.includes(activeTool) ? activeTool : undefined);
  if (candidateTool) {
    const persona = toolSpeakerPersona(candidateTool);
    const op = toolDisplayLabel(candidateTool);
    if (text?.startsWith("正在处理工具结果")) return `${persona.name} · 已返回结果`;
    return op && op !== persona.name ? `${persona.name} · ${op}` : `${persona.name} 正在查询资料`;
  }
  return text || undefined;
}
