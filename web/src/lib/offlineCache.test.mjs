import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  clearOfflineTrips,
  formatOfflineSizeKb,
  OFFLINE_CACHE_KEY,
  offlineStorageKey,
  readOfflineTrips,
  removeOfflineTrip,
  saveOfflineTrip,
} from "./offlineCache.ts";

function makeMemoryStorage(throwAfterBytes) {
  const store = new Map();
  return {
    getItem(k) {
      return store.get(k) ?? null;
    },
    setItem(k, v) {
      if (throwAfterBytes && v.length > throwAfterBytes) {
        throw new Error("QuotaExceededError");
      }
      store.set(k, v);
    },
    removeItem(k) {
      store.delete(k);
    },
  };
}

const sampleItinerary = (dest) => ({
  title: `${dest}3日游`,
  destination: dest,
  dateRange: "2026-10-01 至 2026-10-03",
  travelers: 2,
  budget: 3000,
  estimatedCost: 2600,
  budgetBreakdown: [],
  summary: `${dest}经典路线`,
  transport: [],
  days: [{ date: "2026-10-01", label: "第1天", weather: "晴", temperature: "22°C", items: [], source: { kind: "inference", label: "s" } }],
  unconfirmed: [],
  sources: [],
});

describe("offlineCache", () => {
  it("stores up to 3 trips in LRU order and supports deletion", () => {
    const storage = makeMemoryStorage();
    saveOfflineTrip({ runId: "r1", itinerary: sampleItinerary("杭州") }, storage);
    saveOfflineTrip({ runId: "r2", itinerary: sampleItinerary("苏州") }, storage);
    saveOfflineTrip({ runId: "r3", itinerary: sampleItinerary("南京") }, storage);
    const list = saveOfflineTrip({ runId: "r4", itinerary: sampleItinerary("成都") }, storage);

    assert.equal(list.length, 3);
    assert.deepEqual(
      list.map((t) => t.destination),
      ["成都", "南京", "苏州"],
    );
    assert.ok(formatOfflineSizeKb(list) >= 1);

    const afterRemove = removeOfflineTrip("r3", storage);
    assert.equal(afterRemove.length, 2);

    clearOfflineTrips(storage);
    assert.deepEqual(readOfflineTrips(storage), []);
  });

  it("handles corrupt JSON and quota errors gracefully", () => {
    const corrupt = makeMemoryStorage();
    corrupt.setItem(OFFLINE_CACHE_KEY, "{broken-json");
    assert.deepEqual(readOfflineTrips(corrupt), []);

    const tiny = makeMemoryStorage(400);
    const res = saveOfflineTrip({ runId: "r1", itinerary: sampleItinerary("青岛") }, tiny);
    assert.deepEqual(res, []);

    const existing = makeMemoryStorage(900);
    const saved = saveOfflineTrip({ runId: "r1", itinerary: sampleItinerary("苏州") }, existing);
    assert.equal(saved.length, 1);
    const oversized = sampleItinerary("北京");
    oversized.summary = "长".repeat(800);
    const afterFail = saveOfflineTrip({ runId: "r2", itinerary: oversized }, existing);
    assert.equal(afterFail.length, 1);
    assert.equal(afterFail[0].destination, "苏州");
  });

  it("isolates storage by scope key when provided", () => {
    const storage = makeMemoryStorage();
    saveOfflineTrip({ runId: "r1", itinerary: sampleItinerary("杭州"), scope: "u1" }, storage);
    saveOfflineTrip({ runId: "r2", itinerary: sampleItinerary("成都"), scope: "u2" }, storage);

    assert.equal(readOfflineTrips(storage, "u1")[0].destination, "杭州");
    assert.equal(readOfflineTrips(storage, "u2")[0].destination, "成都");
    assert.equal(readOfflineTrips(storage).length, 0);
    assert.ok(storage.getItem(offlineStorageKey("u1")));
  });
});
