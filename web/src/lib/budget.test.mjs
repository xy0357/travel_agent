import assert from "node:assert/strict";
import test from "node:test";
import { normalizeAgentItinerary } from "./normalize.ts";
import { openItineraryPrintView } from "./printItinerary.ts";

test("budget keeps unpriced rows and attaches provenance by stable identity", () => {
  const result = normalizeAgentItinerary({ request_summary: { destination: "杭州" },
    budget_estimate: { total_cny: 600, breakdown: [
      { id: "food", item: "餐饮", amount_cny: 600 }, { id: "ticket", item: "儿童门票", amount_cny: null }] },
    advisories: [{ code: "budget_line_provenance", line_id: "food", line_index: 1,
      item: "餐饮", amount_cny: 600, status: "planning_estimate", calculation: "100元/人餐×6=600元",
      basis: "模型预留，非餐厅报价", sources: [] }] });
  assert.equal(result.budgetBreakdown.length, 2);
  assert.equal(result.budgetBreakdown[0].calculation, "100元/人餐×6=600元");
  assert.equal(result.budgetBreakdown[0].basis, "模型预留，非餐厅报价");
  assert.equal(result.budgetBreakdown[1].value, null);
  assert.equal(result.budgetBreakdown[1].provenanceStatus, "unknown");
});

test("stale or mismatching budget provenance cannot attach to an equal priced row", () => {
  const result = normalizeAgentItinerary({ request_summary: { destination: "杭州" },
    budget_estimate: { total_cny: 50, breakdown: [{ id: "a", item: "午餐", amount_cny: 50 }] },
    advisories: [{ code: "budget_line_provenance", line_id: "a", item: "另一笔餐费", amount_cny: 50,
      status: "verified", calculation: "should not bind", sources: [] }] });
  assert.equal(result.budgetBreakdown[0].provenanceStatus, "unknown");
  assert.equal(result.budgetBreakdown[0].calculation, undefined);
});

test("manual handoff keeps endpoints and uncertainty in normalized and printed output", () => {
  const raw = { request_summary: { destination: "苏州" },
    transport_coverage: [{ id: "return", day_index: 0, date: "2026-11-20", from_name: "平江路", to_name: "苏州站", status: "pending" }],
    advisories: [{ code: "local_transfer_manual_arrangement", managed_by: "manual_transfer_fallback", leg_id: "return",
      day_index: 0, date: "2026-11-20", from_name: "平江路", to_name: "苏州站", status: "pending",
      recommended_mode: "出租车", arrival_deadline: "17:50", message: "起终点自行安排，具体路线、耗时、费用待确认" }] };
  const itinerary = normalizeAgentItinerary(raw);
  assert.equal(itinerary.manualTransfers.length, 1);
  assert.equal(itinerary.manualTransfers[0].from, "平江路");
  assert.equal(itinerary.manualTransfers[0].arrivalDeadline, "17:50");
  let html = "";
  const originalWindow = globalThis.window;
  globalThis.window = { open: () => ({ document: { open() {}, close() {}, write(value) { html = value; } } }) };
  try { assert.equal(openItineraryPrintView(itinerary), true); }
  finally { globalThis.window = originalWindow; }
  assert.match(html, /平江路 → 苏州站/);
  assert.match(html, /自行安排/);
  assert.match(html, /17:50/);
  raw.transport_coverage[0].status = "verified";
  assert.equal(normalizeAgentItinerary(raw).manualTransfers.length, 0);
});
