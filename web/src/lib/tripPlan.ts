import type { TraceEvent } from "../types";

export const tripPlanIntro = "请按以下路线规划行程。";

export interface TripPlanDraft {
  origin: string;
  destination: string;
  stops: { name: string; kind: "停留" | "中转" }[];
  start: string;
  end: string;
  travelers: string;
  budget: string;
  roundTrip: boolean;
  transportMode?: "auto" | "rail" | "driving";
  preferences: string;
}

export function emptyTripPlan(origin = ""): TripPlanDraft {
  return { origin, destination: "", stops: [], start: "", end: "", travelers: "", budget: "", roundTrip: false, transportMode: "auto", preferences: "" };
}

export function tripPlanRequest(values: TripPlanDraft): string {
  const { origin, destination, stops, start, end, travelers, budget, roundTrip, transportMode, preferences } = values;
  return [
    tripPlanIntro,
    `出发地：${origin.trim()}`,
    ...stops.filter(stop => stop.name.trim()).map((stop, index) => `${index + 1}. ${stop.kind}：${stop.name.trim()}`),
    `最终目的地：${destination.trim()}`,
    `往返安排：${roundTrip ? "安排往返" : "只安排单程"}`,
    transportMode === "driving"
      ? "出行方式：自驾（全程驾车规划路线，无需铁路班次）"
      : transportMode === "rail"
        ? "出行方式：高铁 / 火车"
        : "",
    start && `出发日期：${start}`,
    end && `结束日期：${end}`,
    travelers && `共${travelers}人`,
    budget && `总预算${budget}元`,
    preferences.trim() && `旅行偏好：${preferences.trim()}`,
  ].filter(Boolean).join("\n");
}

export function runModelUsage(events: TraceEvent[]) {
  let context: TraceEvent["context"];
  let prompt = 0;
  let completion = 0;
  let cached = 0;
  let cacheReported = true;
  for (const event of events) {
    if (event.context) context = event.context;
    if (!event.usage) continue;
    prompt += event.usage.promptTokens;
    completion += event.usage.completionTokens;
    cached += event.usage.cachedTokens ?? 0;
    if (event.usage.promptTokens > 0 && event.usage.cachedTokens === undefined) cacheReported = false;
  }
  return {
    context,
    prompt,
    completion,
    cacheRate: cacheReported && prompt > 0 ? Math.min(100, 100 * cached / prompt) : undefined,
  };
}
