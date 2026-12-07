import assert from "node:assert/strict";
import { test } from "node:test";
import { runModelUsage, tripPlanRequest } from "./tripPlan.ts";

test("a structured request keeps the order and distinction between stops and transfers", () => {
  const query = tripPlanRequest({
    origin: " 上海市 ", destination: "杭州",
    stops: [{ name: "苏州", kind: "中转" }, { name: "南京", kind: "停留" }],
    start: "2026-11-08", end: "2026-11-10", travelers: "2", budget: "2000",
    roundTrip: false, preferences: "优先二等座",
  });
  assert.equal(query, "请按以下路线规划行程。\n出发地：上海市\n1. 中转：苏州\n2. 停留：南京\n最终目的地：杭州\n往返安排：只安排单程\n出发日期：2026-11-08\n结束日期：2026-11-10\n共2人\n总预算2000元\n旅行偏好：优先二等座");
});

test("context shows the latest request while cache rate sums only measured runs", () => {
  const events = [
    { context: { tokens: 500, budget: 2000 } },
    { usage: { promptTokens: 100, completionTokens: 20, cachedTokens: 0 } },
    { context: { tokens: 1000, budget: 2000 } },
    { usage: { promptTokens: 300, completionTokens: 50, cachedTokens: 100 } },
  ];
  assert.deepEqual(runModelUsage(events), {
    context: { tokens: 1000, budget: 2000 }, prompt: 400, completion: 70, cacheRate: 25,
  });
  assert.equal(runModelUsage([{ usage: { promptTokens: 10, cachedTokens: 0, completionTokens: 0 } }]).cacheRate, 0);
  assert.equal(runModelUsage([...events, { usage: { promptTokens: 10, completionTokens: 0 } }]).cacheRate, undefined);
});

test("self-drive transportMode emits driving directive while auto preserves default output", () => {
  const driveReq = tripPlanRequest({
    origin: "上海",
    destination: "莫干山",
    stops: [],
    start: "2026-11-08",
    end: "2026-11-09",
    travelers: "2",
    budget: "1500",
    roundTrip: true,
    transportMode: "driving",
    preferences: "",
  });
  assert.ok(driveReq.includes("出行方式：自驾（全程驾车规划路线，无需铁路班次）"));
  const autoReq = tripPlanRequest({
    origin: "上海",
    destination: "苏州",
    stops: [],
    start: "",
    end: "",
    travelers: "",
    budget: "",
    roundTrip: false,
    transportMode: "auto",
    preferences: "",
  });
  assert.ok(!autoReq.includes("出行方式："));
});
