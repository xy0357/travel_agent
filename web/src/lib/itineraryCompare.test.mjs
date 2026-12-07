import assert from "node:assert/strict";
import test from "node:test";
import { compareItineraries, isRainyDay, rainyPlanBPrompt } from "./itineraryCompare.ts";

const makeDay = (date, weather, titles) => ({
  date,
  label: date,
  weather,
  temperature: "15–22°C",
  items: titles.map((title) => ({
    title,
    kind: "attraction",
    description: title,
    source: { kind: "inference", label: "规划推导" },
  })),
  source: { kind: "tool", label: "气象" },
});

const makeItinerary = (destination, estimatedCost, days) => ({
  title: `${destination}行程`,
  destination,
  dateRange: "2026-10-01 至 2026-10-02",
  travelers: 2,
  budget: 2000,
  estimatedCost,
  budgetBreakdown: [],
  summary: destination,
  transport: [
    { from: "上海", to: destination, mode: "高铁", duration: "30分", detail: "G7012", source: { kind: "tool", label: "12306" } },
  ],
  days,
  unconfirmed: estimatedCost === null ? ["费用待确认"] : [],
  sources: [],
});

test("rainy day detection and Plan B prompt generation", () => {
  const rain = makeDay("2026-10-01", "小雨转阵雨", ["西湖"]);
  const clear = makeDay("2026-10-02", "晴", ["灵隐寺"]);
  assert.equal(isRainyDay(rain), true);
  assert.equal(isRainyDay(clear), false);
  const prompt = rainyPlanBPrompt(rain, 0);
  assert.ok(prompt.startsWith("@本地模型 第1天（2026-10-01）预报小雨转阵雨"));
  assert.ok(prompt.includes("室内"));
});

test("compareItineraries computes cost delta, sight diffs, and shared attractions", () => {
  const left = makeItinerary("苏州", 1200, [makeDay("2026-10-01", "晴", ["拙政园", "平江路"])]);
  const right = makeItinerary("苏州", 950, [
    makeDay("2026-10-01", "小雨", ["拙政园", "苏州博物馆"]),
    makeDay("2026-10-02", "晴", ["诚品书店"]),
  ]);
  const cmp = compareItineraries(left, right);
  assert.equal(cmp.leftDays, 1);
  assert.equal(cmp.rightDays, 2);
  assert.equal(cmp.costDelta, -250);
  assert.deepEqual(cmp.sharedSights, ["拙政园"]);
  assert.deepEqual(cmp.onlyInLeft, ["平江路"]);
  assert.deepEqual(cmp.onlyInRight, ["苏州博物馆", "诚品书店"]);
  assert.equal(cmp.leftRailCount, 1);
});
