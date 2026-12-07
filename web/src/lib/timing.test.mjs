import assert from "node:assert/strict";
import test from "node:test";
import { normalizeAgentItinerary } from "./normalize.ts";

test("ordinary visits show approximate duration while booked trains retain real times", () => {
  const plan = normalizeAgentItinerary({ answer: "成都", request_summary: { destination: "成都" }, days: [{
    date: "2026-11-21", items: [
      { title: "熊猫基地", time_slot: "12:08-14:38", duration_min: 150, fixed_time: false, source: { kind: "inference" } },
      { title: "返程列车", time_slot: "18:57-20:05", duration_min: 68, source: { kind: "tool", tool: "rail__get-tickets", evidence_id: "rail" } },
      { title: "预约参观", time_slot: "15:00-16:00", duration_min: 60, fixed_time: true, source: { kind: "inference" } },
    ],
  }] });
  assert.equal(plan.days[0].items[0].start, "建议下午");
  assert.equal(plan.days[0].items[0].end, "约150分钟");
  assert.equal(plan.days[0].items[1].start, "18:57");
  assert.equal(plan.days[0].items[2].start, "15:00");
});
