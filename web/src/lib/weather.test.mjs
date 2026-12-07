import assert from "node:assert/strict";
import test from "node:test";
import { normalizeAgentItinerary } from "./normalize.ts";

test("missing weather stays deliverable and has a query state", () => {
  const trip = normalizeAgentItinerary({ request_summary: { destination: "杭州" }, days: [{ date: "2026-11-14", weather: null, items: [] }] });
  assert.equal(trip.days[0].weather, "天气待查询，可自行查询");
  assert.equal(trip.days[0].weatherPending, true);
});

test("weather query identity and retrieved time survive normalization", () => {
  const trip = normalizeAgentItinerary({ request_summary: { destination: "杭州" }, days: [{ date: "2026-11-14", weather: { text: "晴", place_id: "lake", temp_min: 18, temp_max: 26, source: { kind: "tool", tool: "open_meteo__weather_forecast", retrieved_at: "2026-11-12T01:00:00Z" } }, items: [] }] });
  assert.equal(trip.days[0].weatherPending, false);
  assert.equal(trip.days[0].weatherPlaceId, "lake");
  assert.equal(trip.days[0].weatherRetrievedAt, "2026-11-12T01:00:00Z");
});
