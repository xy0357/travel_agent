import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  buildDayConnectorSegments,
  dayColor,
  formatDistanceMeters,
  haversineMeters,
  nextStopInfo,
} from "./mapGeometry.ts";

describe("mapGeometry helpers", () => {
  it("computes haversine meters and human readable distance labels", () => {
    const westLake = { latitude: 30.259, longitude: 120.148 };
    const leifeng = { latitude: 30.231, longitude: 120.148 };
    const dist = haversineMeters(westLake, leifeng);
    assert.ok(dist > 2800 && dist < 3400);
    assert.equal(formatDistanceMeters(340), "340m");
    assert.equal(formatDistanceMeters(dist), `${(dist / 1000).toFixed(1)}km`);
  });

  it("assigns day-aligned colors for verified and estimated segments", () => {
    const entries = [
      {
        id: "d1-0",
        dayIndex: 0,
        dayDate: "2026-10-01",
        dayLabel: "第1天",
        order: 1,
        title: "A",
        description: "",
        geo: { latitude: 30.25, longitude: 120.14 },
      },
      {
        id: "d1-1",
        dayIndex: 0,
        dayDate: "2026-10-01",
        dayLabel: "第1天",
        order: 2,
        title: "B",
        description: "",
        geo: { latitude: 30.26, longitude: 120.15 },
      },
      {
        id: "d2-0",
        dayIndex: 1,
        dayDate: "2026-10-02",
        dayLabel: "第2天",
        order: 3,
        title: "C",
        description: "",
        geo: { latitude: 30.27, longitude: 120.12 },
      },
    ];
    const transport = [
      {
        from: "X",
        to: "Y",
        mode: "walking",
        duration: "12分",
        detail: "",
        dayIndex: 1,
        routeGeometry: [
          { latitude: 30.27, longitude: 120.12 },
          { latitude: 30.275, longitude: 120.125 },
        ],
        source: { kind: "tool", label: "高德" },
      },
    ];

    const segs = buildDayConnectorSegments(entries, transport, null);
    const est = segs.find((s) => !s.verified);
    const ver = segs.find((s) => s.verified);
    assert.ok(est);
    assert.ok(ver);
    assert.equal(est.color, dayColor(0));
    assert.equal(ver.color, dayColor(1));
    assert.match(ver.label, /步行 12分/);
    assert.match(est.label, /^约 /);
  });

  it("finds next located stop on the same day", () => {
    const entries = [
      {
        id: "d1-0",
        dayIndex: 0,
        dayDate: "2026-10-01",
        dayLabel: "第1天",
        order: 1,
        title: "起点",
        description: "",
        geo: { latitude: 30.25, longitude: 120.14 },
      },
      {
        id: "d1-1",
        dayIndex: 0,
        dayDate: "2026-10-01",
        dayLabel: "第1天",
        order: 2,
        title: "终点",
        description: "",
        geo: { latitude: 30.255, longitude: 120.145 },
      },
    ];
    const next = nextStopInfo(entries, "d1-0");
    assert.ok(next);
    assert.equal(next.nextEntry.id, "d1-1");
    assert.ok(next.distanceMeters && next.distanceMeters > 400);
  });
});
