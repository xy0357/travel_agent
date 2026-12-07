import assert from "node:assert/strict";
import test from "node:test";
import { normalizeAgentItinerary } from "./normalize.ts";

test("route query targets retain server IDs, day, date and intercity kind", () => {
  const result = normalizeAgentItinerary({
    request_summary: { destination: "成都" }, days: [],
    transport_coverage: [
      { id: "leg-local", day_index: 1, date: "2026-11-22", from_name: "人民公园", to_name: "成都东站", mode: "transit", kind: "departure", status: "self_arranged" },
      { id: "leg-rail", day_index: 1, date: "2026-11-22", from_name: "成都东站", to_name: "重庆西站", mode: "rail", kind: "intercity", status: "verified" },
    ],
  });
  assert.equal(result.transportCoverage[0].id, "leg-local");
  assert.equal(result.transportCoverage[0].date, "2026-11-22");
  assert.equal(result.transportCoverage[0].dayIndex, 1);
  assert.equal(result.transportCoverage[0].kind, "departure");
  assert.equal(result.transportCoverage[0].mode, "transit");
  assert.equal(result.transportCoverage[1].kind, "intercity");
});

test("parent and child place evidence remain independently visible", () => {
  const result = normalizeAgentItinerary({
    request_summary: { destination: "成都" }, days: [],
    place_coverage: [
      { name: "人民公园", parent_name: null, status: "verified", place_id: "park", day_indexes: [0], required: true },
      { name: "鹤鸣茶社", parent_name: "人民公园", status: "pending", place_id: null, day_indexes: [0], required: false },
    ],
  });
  assert.deepEqual(result.placeCoverage, [
    { name: "人民公园", parentName: undefined, status: "verified", placeId: "park", dayIndexes: [0], required: true },
    { name: "鹤鸣茶社", parentName: "人民公园", status: "pending", placeId: undefined, dayIndexes: [0], required: false },
  ]);
});

test("older itinerary without place ledger remains usable", () => {
  assert.equal(normalizeAgentItinerary({ request_summary: { destination: "成都" }, days: [] }).placeCoverage, undefined);
});
