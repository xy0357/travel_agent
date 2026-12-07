import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  computeDockScale,
  computeMagneticOffset,
  computeMorphOriginTransform,
  computeSmartPopoverPosition,
  computeTiltAngles,
  filterCommandItems,
  normalizeMarqueeRect,
  rectsIntersect,
  toastBus,
} from "./motionPrimitives.ts";

describe("motionPrimitives math", () => {
  it("computes smooth bounded magnetic pull inside radius", () => {
    const zero = computeMagneticOffset(90, 0, 72, 7);
    assert.deepEqual(zero, { x: 0, y: 0 });
    const inner = computeMagneticOffset(20, 0, 80, 8);
    assert.ok(inner.x > 0 && inner.x <= 8);
    assert.equal(inner.y, 0);
  });

  it("computes bell-curve dock magnification", () => {
    const center = computeDockScale(0, 1.5, 100);
    const mid = computeDockScale(50, 1.5, 100);
    const edge = computeDockScale(120, 1.5, 100);
    assert.equal(center, 1.5);
    assert.ok(mid > 1 && mid < 1.5);
    assert.equal(edge, 1);
  });

  it("clamps tilt angles to tasteful <= 5 deg bounds", () => {
    const t = computeTiltAngles(2, -2, 8);
    assert.equal(t.rotateX, 5);
    assert.equal(t.rotateY, 5);
    assert.equal(t.glowX, 100);
    assert.equal(t.glowY, 0);
  });

  it("flips smart popover when bottom overflows viewport", () => {
    const pos = computeSmartPopoverPosition(
      { left: 10, top: 720, width: 80, height: 32 },
      { width: 240, height: 140 },
      { width: 800, height: 800 },
      "bottom",
    );
    assert.equal(pos.placement, "top");
    assert.ok(pos.left >= 10);
    assert.ok(pos.top < 720);
  });

  it("ranks command palette items by match quality", () => {
    const items = [
      { id: "map", label: "打开完整地图", group: "视图", keywords: "map" },
      { id: "new", label: "开启新旅程", group: "快捷" },
      { id: "rail", label: "直呼 @12306 查车次", group: "工具", keywords: "train" },
    ];
    const res = filterCommandItems(items, "新旅");
    assert.equal(res[0].id, "new");
    const sub = filterCommandItems(items, "map");
    assert.equal(sub[0].id, "map");
  });

  it("normalizes marquee rectangle and detects intersections", () => {
    const r = normalizeMarqueeRect({ x: 120, y: 140 }, { x: 40, y: 60 });
    assert.equal(r.left, 40);
    assert.equal(r.top, 60);
    assert.equal(r.width, 80);
    assert.equal(r.height, 80);
    assert.equal(
      rectsIntersect(r, { left: 100, top: 100, right: 150, bottom: 150, width: 50, height: 50 }),
      true,
    );
    assert.equal(
      rectsIntersect(r, { left: 200, top: 200, right: 240, bottom: 240, width: 40, height: 40 }),
      false,
    );
  });

  it("computes bounded FLIP origin transform offsets and scales", () => {
    const t = computeMorphOriginTransform(
      { left: 20, top: 40, width: 80, height: 40 },
      { left: 200, top: 200, width: 400, height: 200 },
    );
    assert.equal(t.dx, -340);
    assert.equal(t.dy, -240);
    assert.equal(t.scaleX, 0.2);
    assert.equal(t.scaleY, 0.2);

    const tiny = computeMorphOriginTransform(
      { left: 0, top: 0, width: 4, height: 4 },
      { left: 0, top: 0, width: 1000, height: 1000 },
    );
    assert.equal(tiny.scaleX, 0.18);
    assert.equal(tiny.scaleY, 0.18);
  });
});

describe("toastBus", () => {
  it("caps stacked toasts at 5 and dismisses cleanly", () => {
    toastBus.clear();
    const ids = [];
    for (let i = 0; i < 7; i += 1) {
      ids.push(toastBus.push({ title: `msg-${i}`, durationMs: 0 }));
    }
    const all = toastBus.getAll();
    assert.equal(all.length, 5);
    assert.equal(all[0].title, "msg-6");
    toastBus.dismiss(ids[6]);
    assert.equal(toastBus.getAll().length, 4);
    toastBus.clear();
  });
});
