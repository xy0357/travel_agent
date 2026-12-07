import type { Itinerary, TravelDay } from "../types";

export function isRainyDay(day: TravelDay): boolean {
  return /雨|雪|雷|暴雨|阵雨|台风|冰雹/.test(day.weather ?? "");
}

export function rainyPlanBPrompt(day: TravelDay, dayIndex: number): string {
  const weather = (day.weather || "降雨").trim();
  return `@本地模型 第${dayIndex + 1}天（${day.date}）预报${weather}，请把当天户外景点替换为同城室内景点或博物馆作为雨天 Plan B，保留已锁定班次与住宿`;
}

export interface ItineraryComparison {
  leftDays: number;
  rightDays: number;
  leftCost: number | null;
  rightCost: number | null;
  costDelta: number | null;
  leftSights: string[];
  rightSights: string[];
  onlyInLeft: string[];
  onlyInRight: string[];
  sharedSights: string[];
  leftUnconfirmed: number;
  rightUnconfirmed: number;
  leftRailCount: number;
  rightRailCount: number;
}

const isSightLike = (kind?: string) => {
  const k = (kind ?? "").toLowerCase();
  return !k || ["attraction", "sightseeing", "activity", "visit", "sight", "景点", "游览", "参观"].includes(k);
};

const uniqueSights = (itinerary: Itinerary): string[] => {
  const names: string[] = [];
  const seen = new Set<string>();
  for (const day of itinerary.days) {
    for (const item of day.items) {
      const title = item.title.trim();
      if (!title || !isSightLike(item.kind) || seen.has(title)) continue;
      seen.add(title);
      names.push(title);
    }
  }
  return names;
};

const countRailLegs = (itinerary: Itinerary): number =>
  itinerary.transport.filter((leg) => /高铁|动车|铁路|火车|rail/i.test(`${leg.mode} ${leg.detail}`)).length;

export function compareItineraries(left: Itinerary, right: Itinerary): ItineraryComparison {
  const leftSights = uniqueSights(left);
  const rightSights = uniqueSights(right);
  const leftSet = new Set(leftSights);
  const rightSet = new Set(rightSights);
  const costDelta =
    left.estimatedCost !== null && right.estimatedCost !== null
      ? Math.round((right.estimatedCost - left.estimatedCost) * 100) / 100
      : null;

  return {
    leftDays: left.days.length,
    rightDays: right.days.length,
    leftCost: left.estimatedCost,
    rightCost: right.estimatedCost,
    costDelta,
    leftSights,
    rightSights,
    onlyInLeft: leftSights.filter((title) => !rightSet.has(title)),
    onlyInRight: rightSights.filter((title) => !leftSet.has(title)),
    sharedSights: leftSights.filter((title) => rightSet.has(title)),
    leftUnconfirmed: left.unconfirmed.length,
    rightUnconfirmed: right.unconfirmed.length,
    leftRailCount: countRailLegs(left),
    rightRailCount: countRailLegs(right),
  };
}
