import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { filterSessions, isRetryRequest, shouldSubmitMessage, statusFromApi, travelSessionTitle } from "./ui.ts";
import { projectEvent } from "./api.ts";
import { normalizeAgentItinerary } from "./normalize.ts";
import { sceneryPhotos, sceneryPrompt, selectScenery } from "./scenery.ts";
import { destinationPresentation } from "../features/workbench/sessionState.ts";
import { chinaRegions, displayTravelRequest, readOrigin, rememberOrigin, resolveOrigin, withOrigin } from "./origin.ts";
import { destinationIdeas, destinationPrompt, destinationThemes } from "./destinations.ts";
import { destinationPhotos } from "./destinationPhotos.ts";
import { watchRunCompletion } from "./runCompletion.ts";
import { coordinateToWorld, fitCoordinateView, gcj02ToWgs84, itineraryMapEntries, isValidGeo, parseRouteGeometry, visibleOsmTiles, worldToCoordinate } from "./mapGeometry.ts";
import { openItineraryPrintView } from "./printItinerary.ts";

test("evidence success does not hide incomplete experience in the event contract", () => {
  const event = projectEvent({ event: "output_validated", evidence_status: "passed", experience_status: "needs_revision",
    experience_issues: ["第2天尚未安排游览", 42] });
  assert.deepEqual(event.assessment, { evidence: "passed", experience: "needs_revision", issues: ["第2天尚未安排游览"] });
  assert.equal(projectEvent({ event: "output_validated", schema_ok: true }).assessment, undefined);
});
import { placeNavigation, routeNavigation } from "./navigation.ts";

test("self arranged transfers expose available window without verified travel claims", () => {
  const itinerary = normalizeAgentItinerary({
    answer: "杭州一日游", request_summary: { destination: "杭州" }, days: [],
    transport: [{ status: "self_arranged", mode: "self_arranged", from_name: "西湖", to_name: "杭州东站",
      departure_window: "19:00-20:41", arrival_deadline: "20:41", summary: "请在窗口内自行衔接。",
      source: { kind: "inference" } }],
    transport_coverage: [{ id: "local", day_index: 0, from_name: "西湖", to_name: "杭州东站",
      status: "self_arranged", departure_window: "19:00-20:41", arrival_deadline: "20:41" }],
  });
  assert.equal(itinerary.transport[0].status, "self_arranged");
  assert.equal(itinerary.transport[0].mode, "自行衔接");
  assert.equal(itinerary.transport[0].availableWindow, "19:00-20:41");
  assert.equal(itinerary.transport[0].arrivalDeadline, "20:41");
  assert.equal(itinerary.transport[0].duration, "耗时由出行者确认");
  assert.equal(itinerary.transport[0].source.kind, "inference");
  assert.equal(itinerary.transportCoverage[0].status, "self_arranged");
  assert.equal(itinerary.transportCoverage[0].availableWindow, "19:00-20:41");
});

test("destination images retain remote, local and fallback provenance across run and history views", () => {
  const local = sceneryPhotos[0];
  const destination = local.city;
  const remote = destinationPresentation({ destination_images: ["https://example.test/photo.jpg"] }, destination);
  assert.deepEqual(remote, {
    image: "https://example.test/photo.jpg",
    label: "来自小红书搜索结果",
    credit: null,
  });
  const saved = destinationPresentation({}, destination);
  assert.ok(saved.image.startsWith("/images/destinations/"));
  assert.ok(saved.credit.startsWith("/images/destinations/credits.html#"));
  assert.ok(saved.label.endsWith(" · 历史实拍"));
  assert.equal(destinationPresentation({}, "").image, null);
  assert.equal(destinationPresentation({}, "未收录目的地").image,
    `/api/destination-image?destination=${encodeURIComponent("未收录目的地")}`);
  assert.equal(destinationPresentation({ destination_images: [""] }, destination).image, "");
  assert.equal(destinationPresentation({ destination_images: [""] }, destination).credit, saved.credit);
});

test("navigation uses verified GCJ points and searches names for unknown coordinates", () => {
  const marker = new URL(placeNavigation("西湖 & 湖滨", "杭州", { longitude: 120.15, latitude: 30.25 }, "GCJ-02"));
  assert.equal(marker.pathname, "/marker");
  assert.equal(marker.searchParams.get("name"), "西湖 & 湖滨");
  assert.equal(new URL(placeNavigation("西湖", "杭州", { longitude: 120.15, latitude: 30.25 }, "WGS84")).pathname, "/search");
  assert.equal(new URL(placeNavigation("西湖", "杭州", { longitude: 0, latitude: 0 }, "GCJ-02")).pathname, "/search");
  const from = { name: "车站", coordinateSystem: "GCJ-02", geo: { longitude: 120.15, latitude: 30.25 } };
  assert.equal(new URL(routeNavigation(from, { ...from, name: "景点" }, "walking")).searchParams.get("mode"), "walk");
  assert.equal(routeNavigation(from, { ...from, coordinateSystem: "WGS84" }, "walking"), undefined);
});

test("workspace colors stay aligned with the blue brand without green route or budget colors", () => {
  const brand = readFileSync(new URL("../brand.css", import.meta.url), "utf8");
  const styles = readFileSync(new URL("../styles.css", import.meta.url), "utf8");
  const tripDetails = readFileSync(new URL("../components/TripDetails.tsx", import.meta.url), "utf8");
  const amap = readFileSync(new URL("../components/AmapJsMap.tsx", import.meta.url), "utf8");
  const itineraryMap = readFileSync(new URL("../components/ItineraryMap.tsx", import.meta.url), "utf8");
  const routePalette = amap.match(/DAY_COLORS\s*=\s*(\[[^\]]+\])/)[1];

  assert.match(brand, /--accent:\s*#2458d3/i);
  assert.match(styles, /--action:\s*#2458d3/i);
  assert.doesNotMatch(`${brand}\n${styles}\n${tripDetails}`, /#(?:28674f|1d503d|428059|42835e)\b|var\(--green\)|text-green|dot-green|"green"/i);
  assert.match(tripDetails, /"blue",\s*"orange",\s*"coral",\s*"purple"/);
  assert.equal(itineraryMap.match(/DAY_COLORS\s*=\s*(\[[^\]]+\])/)[1], routePalette);
  assert.doesNotMatch(routePalette, /#42835e/i);
  assert.equal(new Set(routePalette.match(/#[0-9a-f]{6}/gi)).size, 6);
});

test("pre-JavaScript startup shell uses the current workspace palette", () => {
  const html = readFileSync(new URL("../../index.html", import.meta.url), "utf8");

  assert.match(html, /name="theme-color" content="#fcfbf9"/i);
  assert.match(html, /color:#19243b/);
  assert.match(html, /color:#2458d3/);
  assert.doesNotMatch(html, /#343a34|#292e2b/i);
});

test("normalization retains lodging quote provenance and rejects executable rule links", () => {
  const raw = { request_summary: { destination: "杭州" }, days: [{ items: [{ title: "西湖", place_ids: ["p"] }] }], map_places: [{ id: "p", name: "西湖", geo: { lng: 120.15, lat: 30.25 }, coordinate_system: "GCJ-02", day_indexes: [0] }], hotel_search: { status: "ready", offers: [{ id: "1", name: "测试酒店", quote: { amount: 100 }, total_reference: 200 }], notes: ["税费未知"] }, attraction_rules: [{ name: "规则", source_url: "javascript:alert(1)" }] };
  const result = normalizeAgentItinerary(raw);
  assert.equal(result.hotelSearch.offers[0].total, 200);
  assert.equal(result.hotelSearch.notes[0], "税费未知");
  assert.equal(result.attractionRules[0].sourceUrl, "");
  assert.equal(new URL(result.days[0].items[0].navigationUrl).pathname, "/marker");
});

test("missing and explicitly empty route ledgers remain distinct for legacy itinerary status", () => {
  const base = { request_summary: { destination: "杭州" }, days: [{ date: "2026-11-01", items: [] }] };
  assert.equal(normalizeAgentItinerary(base).transportCoverage, undefined);
  assert.deepEqual(normalizeAgentItinerary({ ...base, transport_coverage: [] }).transportCoverage, []);
});

test("knowledge source labels do not imply a verified source", () => {
  const unverifiedNote = "未找到可核验的来源；此项仅作规划建议，出行前请进一步确认。";
  const itinerary = normalizeAgentItinerary({
    request_summary: { destination: "杭州" },
    days: [{ date: "2026-11-01", items: [{ title: "西湖", source: { kind: "knowledge", note: unverifiedNote } }] }],
  });
  assert.equal(itinerary.days[0].items[0].source.label, "参考资料");
  assert.equal(itinerary.sources[0].label, "参考资料");
  assert.equal(itinerary.sources[0].detail, unverifiedNote);
});

test("print view escapes itinerary text and disconnects its opener", () => {
  const previousWindow = globalThis.window;
  let html = "";
  const popup = { opener: {}, document: { open() {}, write(value) { html = value; }, close() {} } };
  globalThis.window = { open: () => popup };
  try {
    assert.equal(openItineraryPrintView({ destination: "<script>bad</script>", title: "Trip", dateRange: "待定", travelers: null, summary: "", days: [], transport: [{ from: "少年宫", to: "洪春桥", mode: "公共交通", duration: "约 20 分钟", detail: "乘坐7路", source: { kind: "tool", label: "查询路线" }, alternatives: [{ from: "少年宫", to: "洪春桥", mode: "公共交通", routeName: "27B路", instruction: "与主方案互为备选，二选一乘坐。", source: { kind: "tool", label: "查询路线" } }] }], budgetBreakdown: [], estimatedCost: null, sources: [], unconfirmed: [] }), true);
    assert.equal(popup.opener, null);
    assert.match(html, /&lt;script&gt;bad&lt;\/script&gt;/);
    assert.match(html, /备选方案（按所示起终点选择）/);
    assert.match(html, /27B路/);
    assert.match(html, /查询路线/);
    assert.doesNotMatch(html, /<script>bad/);
  } finally {
    globalThis.window = previousWindow;
  }
});

test("retry recognition keeps explicit changed travel requirements", () => {
  for (const text of ["重试", " 请重试一次。 ", "再试一次", "重新生成"]) assert.equal(isRetryRequest(text), true);
  for (const text of ["重试，改去厦门", "想去厦门玩3天", ""]) assert.equal(isRetryRequest(text), false);
});

test("transport fares retain free legs and distinguish incomplete totals", () => {
  const fare = (values) => normalizeAgentItinerary({ transport: [{ route_steps: values.map((fare_cny) => ({ fare_cny })) }] }).transport[0];
  assert.equal(fare([0]).cost, 0);
  assert.equal(fare([310, 0]).cost, 310);
  assert.equal(fare([310, null]).cost, undefined);
  assert.equal(fare([310, null]).knownCost, 310);
  assert.equal(fare([310, null]).costStatus, "partial");
  assert.equal(fare([null]).costStatus, "unknown");
  assert.equal(fare([]).cost, undefined);
  assert.equal(fare([-1]).cost, undefined);
});

test("transport alternatives retain route details and readable evidence labels", () => {
  const itinerary = normalizeAgentItinerary({
    request_summary: { destination: "杭州" },
    transport: [{
      from_name: "少年宫", to_name: "洪春桥", mode: "transit", source: { kind: "tool", tool: "data__amap_route" },
      alternatives: [{ from_name: "少年宫", to_name: "洪春桥", mode: "transit", route_name: "27B路", duration_min: 22, fare_cny: 2, instruction: "与主方案互为备选，二选一乘坐。", source: { kind: "tool", tool: "data__amap_route" } }],
    }],
  });
  assert.deepEqual(itinerary.transport[0].alternatives[0], {
    from: "少年宫", to: "洪春桥", mode: "公共交通", routeName: "27B路", duration: "约 22 分钟", cost: 2,
    instruction: "与主方案互为备选，二选一乘坐。", source: { kind: "tool", label: "查询路线", confidence: undefined, detail: "工具核验" },
  });
  assert.equal(itinerary.transport[0].source.label, "查询路线");
});

test("session title reflects the verified destination instead of bare retry text", () => {
  assert.equal(travelSessionTitle("重试", "厦门市", 3), "厦门市 · 3 天旅行计划");
  assert.equal(travelSessionTitle("重试", "厦门"), "厦门 · 旅行计划");
  assert.equal(travelSessionTitle(" 想去海边 ", ""), "想去海边");
});

test("completion polling loads a terminal result even without an SSE marker", { timeout: 1_000 }, async () => {
  let reads = 0;
  let complete;
  const finished = new Promise((resolve) => { complete = resolve; });
  const watcher = watchRunCompletion(
    async () => ({ status: ++reads < 3 ? "running" : "submitted", answer: "最终答案" }),
    complete,
    () => assert.fail("Unexpected read error"),
    10,
  );
  try {
    assert.equal((await finished).answer, "最终答案");
    assert.equal(reads, 3);
    watcher.check();
    assert.equal(reads, 3);
  } finally { watcher.stop(); }
});

test("completion retries a temporary read failure without resubmitting the run", { timeout: 1_000 }, async () => {
  let reads = 0;
  let errors = 0;
  let complete;
  const finished = new Promise((resolve) => { complete = resolve; });
  const watcher = watchRunCompletion(
    async () => {
      if (++reads === 1) throw new Error("Temporary API failure");
      return { status: "submitted" };
    }, complete, () => { errors += 1; }, 10,
  );
  try {
    watcher.check();
    await finished;
    assert.equal(errors, 1);
    assert.equal(reads, 2);
  } finally { watcher.stop(); }
});

test("duplicate end and disconnect signals share one result request", async () => {
  let release;
  let reads = 0;
  let completed = 0;
  const pending = new Promise((resolve) => { release = resolve; });
  const watcher = watchRunCompletion(() => { reads += 1; return pending; }, () => { completed += 1; }, assert.fail);
  try {
    watcher.check(); watcher.check(); watcher.check();
    assert.equal(reads, 1);
    release({ status: "submitted" });
    await new Promise(setImmediate);
    assert.equal(completed, 1);
    watcher.check();
    assert.equal(reads, 1);
  } finally { watcher.stop(); }
});

test("stopping completion ignores an in-flight result and cancels future reads", async () => {
  let release;
  let reads = 0;
  const pending = new Promise((resolve) => { release = resolve; });
  const watcher = watchRunCompletion(() => { reads += 1; return pending; }, () => assert.fail("Stale result"), assert.fail, 10);
  watcher.check();
  watcher.stop();
  release({ status: "submitted" });
  await new Promise((resolve) => setTimeout(resolve, 30));
  watcher.check();
  assert.equal(reads, 1);
});

test("failed and cancelled runs complete with their own terminal status", async () => {
  for (const status of ["failed", "timeout", "cancelled", "budget_exceeded"]) {
    let seen;
    const watcher = watchRunCompletion(async () => ({ status }), (record) => { seen = record.status; }, assert.fail);
    try {
      watcher.check();
      await new Promise(setImmediate);
      assert.equal(seen, status);
    } finally { watcher.stop(); }
  }
});

test("history search handles Chinese, case, whitespace and session IDs", () => {
  const sessions = [
    { session_id: "session-a", title: "杭州周末两日游" },
    { session_id: "session-b", title: "Dali holiday" },
    { session_id: "session-c" },
  ];
  assert.equal(filterSessions(sessions, "  "), sessions);
  assert.deepEqual(filterSessions(sessions, " 杭州 "), [sessions[0]]);
  assert.deepEqual(filterSessions(sessions, "DALI"), [sessions[1]]);
  assert.deepEqual(filterSessions(sessions, "session-c"), [sessions[2]]);
  assert.deepEqual(filterSessions(sessions, "不存在"), []);
});

test("Enter sends while Shift+Enter preserves a new line", () => {
  assert.equal(shouldSubmitMessage({ key: "Enter", shiftKey: false, isComposing: false }), true);
  assert.equal(shouldSubmitMessage({ key: "Enter", shiftKey: true, isComposing: false }), false);
  assert.equal(shouldSubmitMessage({ key: "a", shiftKey: false, isComposing: false }), false);
});

test("confirming Chinese IME input must not send the message", () => {
  assert.equal(shouldSubmitMessage({ key: "Enter", shiftKey: false, isComposing: true }), false);
  assert.equal(shouldSubmitMessage({ key: "Enter", shiftKey: false, isComposing: false, keyCode: 229 }), false);
});

test("timeouts and unknown terminal states never become completed", () => {
  assert.equal(statusFromApi("timeout"), "timeout");
  assert.equal(statusFromApi("unknown-terminal"), "failed");
  for (const status of ["budget", "budget_exceeded"]) assert.equal(statusFromApi(status), "budget");
  for (const status of ["max_steps", "loop_detected", "replan_limit"]) assert.equal(statusFromApi(status), "stopped");
  for (const status of ["submitted", "finished", "replayed"]) assert.equal(statusFromApi(status), "submitted");
  for (const status of ["queued", "running", "waiting_approval"]) assert.equal(statusFromApi(status), "running");
  assert.equal(statusFromApi("failed"), "failed");
  assert.equal(statusFromApi("cancelled"), "cancelled");
  assert.equal(statusFromApi("cancelling"), "running");
});

test("gallery rotates five distinct photos without repeating the previous group", () => {
  let group = [];
  const seen = new Set();
  // 轮次随图库规模走；随机源也必须足够分散——固定 7 个种子只会循环出相同的
  // 几种排列，图库扩容后永远有几张抽不到。这里用质数取模，覆盖更均匀。
  const rounds = Math.max(24, Math.ceil(sceneryPhotos.length * 3));
  for (let round = 0; round < rounds; round += 1) {
    const previous = group.map((photo) => photo.id);
    group = selectScenery(previous, () => ((round * 37) % 101) / 101);
    assert.equal(group.length, 5);
    assert.equal(new Set(group.map((photo) => photo.id)).size, 5);
    assert.ok(group.every((photo) => !previous.includes(photo.id)));
    group.forEach((photo) => seen.add(photo.id));
  }
  assert.deepEqual(sceneryPhotos.map(photo => photo.id).filter(id => !seen.has(id)).sort(), ["huangshan-valley", "terracotta"]);
});

test("each gallery photo retains a real source, license and matching editable request", () => {
  assert.ok(sceneryPhotos.length >= 10);
  for (const photo of sceneryPhotos) {
    assert.ok(photo.source.startsWith("https://commons.wikimedia.org/wiki/File:"));
    assert.ok(photo.author && photo.licenseUrl.startsWith("https://creativecommons.org/"));
    assert.ok(sceneryPrompt(photo).includes(photo.city));
    assert.ok(sceneryPrompt(photo).includes(photo.label.split(" · ")[1]));
    assert.ok(sceneryPrompt(photo).includes("人数和日期还没确定"));
  }
});

test("missing party and budget data remain unconfirmed without invented amounts", () => {
  const itinerary = normalizeAgentItinerary({ request_summary: { destination: "杭州" }, budget_estimate: { total_cny: 1200 }, days: [] });
  assert.equal(itinerary.travelers, null);
  assert.equal(itinerary.budget, null);
  assert.deepEqual(itinerary.budgetBreakdown, []);
  assert.equal(itinerary.estimatedCost, 1200);
});

test("itinerary details retain advisory messages separately from unconfirmed facts", () => {
  const itinerary = normalizeAgentItinerary({
    request_summary: { destination: "杭州" },
    days: [],
    advisories: [{ message: "推荐每天 3 个景点，当前 4 个。" }, null, {}],
    unconfirmed: ["接驳距离待核验。"],
  });
  assert.deepEqual(itinerary.advisories, ["推荐每天 3 个景点，当前 4 个。"]);
  assert.deepEqual(itinerary.unconfirmed, ["接驳距离待核验。"]);
});

test("itinerary normalization preserves verified map coordinates and real place names", () => {
  const itinerary = normalizeAgentItinerary({
    request_summary: { destination: "杭州" },
    days: [{ date: "2026-10-20", items: [
      { title: "西湖", location: "杭州西湖", geo: { lng: 120.15, lat: 30.24 } },
      { title: "坐标未确认", geo: { lng: 240, lat: 30 } },
      { title: "无坐标" },
    ] }],
  });
  assert.deepEqual(itinerary.days[0].items[0].geo, { latitude: 30.24, longitude: 120.15 });
  assert.equal(itinerary.days[0].items[0].location, "杭州西湖");
  assert.equal(itinerary.days[0].items[1].geo, undefined);
  assert.equal(itinerary.days[0].items[2].geo, undefined);
  const entries = itineraryMapEntries(itinerary);
  assert.equal(entries.length, 3);
  assert.equal(entries.filter((entry) => isValidGeo(entry.geo)).length, 1);
});

test("itinerary normalization keeps no-route coverage as a separate status", () => {
  const itinerary = normalizeAgentItinerary({ transport_coverage: [
    { id: "verified", from_name: "A", to_name: "B", status: "verified" },
    { id: "same-place", from_name: "西湖", to_name: "西湖茶歇", status: "not_required", reason: "起终点已解析为同一地点" },
    { id: "pending", from_name: "B", to_name: "C", status: "pending" },
  ] });
  assert.deepEqual(itinerary.transportCoverage.map((leg) => leg.status), ["verified", "not_required", "pending"]);
});

test("verified route geometry is normalized for map display and rejects invalid points", () => {
  const itinerary = normalizeAgentItinerary({ transport: [{ route_geometry: "120,30;120.01,30.01;bad;181,30" }] });
  assert.deepEqual(itinerary.transport[0].routeGeometry, [
    { longitude: 120, latitude: 30 },
    { longitude: 120.01, latitude: 30.01 },
  ]);
  assert.equal(parseRouteGeometry("120,30"), undefined);
  assert.equal(parseRouteGeometry("bad;181,30"), undefined);
});

test("OSM map projection round-trips coordinates and fits all available points", () => {
  const point = { latitude: 30.24, longitude: 120.15 };
  const restored = worldToCoordinate(coordinateToWorld(point, 14), 14);
  assert.ok(Math.abs(restored.latitude - point.latitude) < 1e-6);
  assert.ok(Math.abs(restored.longitude - point.longitude) < 1e-6);
  assert.equal(fitCoordinateView([], 800, 500), null);
  assert.equal(fitCoordinateView([point], 800, 500).zoom, 17);
  assert.ok(fitCoordinateView([point, { latitude: 30.25, longitude: 120.17 }], 800, 500).zoom > 8);
});

test("OSM tile layout stays inside zoom bounds and uses the credited HTTPS tile host", () => {
  assert.deepEqual(visibleOsmTiles({ latitude: 30, longitude: 120 }, 12, 0, 400), []);
  const tiles = visibleOsmTiles({ latitude: 30, longitude: 120 }, 12, 640, 420);
  assert.ok(tiles.length > 0);
  assert.ok(tiles.every((tile) => tile.url.startsWith("https://tile.openstreetmap.org/12/")));
  assert.ok(tiles.every((tile) => Number.isFinite(tile.left) && Number.isFinite(tile.top)));
});

test("domestic origin options contain valid province-city pairs without foreign choices", () => {
  assert.equal(chinaRegions.length, 34);
  const cities = chinaRegions.flatMap((region) => region.cities);
  assert.equal(cities.length, 391);
  assert.equal(new Set(cities.map((city) => city.code)).size, cities.length);
  assert.ok(chinaRegions.every((region) => region.cities.length > 0));
  assert.ok(!cities.some((city) => /东京|大阪|纽约|巴黎/.test(city.name)));
  assert.equal(resolveOrigin({ provinceCode: "32", cityCode: "3205" }).city.name, "苏州市");
  assert.equal(resolveOrigin({ provinceCode: "33", cityCode: "3205" }), null);
  assert.equal(resolveOrigin({ provinceCode: "32", cityCode: "" }), null);
  assert.equal(resolveOrigin({ provinceCode: "11", cityCode: "1101" }).city.name, "北京市");
});

test("origin is included in the visible request while explicit departure text has priority", () => {
  const selection = { provinceCode: "32", cityCode: "3205" };
  const submitted = withOrigin("  想去杭州玩两天  ", selection);
  assert.equal(submitted, "出发地：江苏省 / 苏州市\n\n想去杭州玩两天");
  assert.equal(displayTravelRequest(submitted), "想去杭州玩两天");
  assert.equal(displayTravelRequest("出发地：杭州市\n想去北京"), "出发地：杭州市\n想去北京");
  assert.equal(withOrigin("从上海出发去杭州", selection), "从上海出发去杭州");
  assert.equal(withOrigin("从上海到杭州怎么玩", selection), "从上海到杭州怎么玩");
  assert.equal(withOrigin("上海出发，去杭州玩两天", selection), "上海出发，去杭州玩两天");
  assert.equal(withOrigin("出发地：杭州市\n想去北京", selection), "出发地：杭州市\n想去北京");
  assert.ok(withOrigin("下周末出发去杭州", selection).startsWith("出发地："));
  assert.ok(withOrigin("从周六到周日去杭州玩两天", selection).startsWith("出发地："));
  assert.ok(withOrigin("从10月12日到14日去杭州", selection).startsWith("出发地："));
  for (const query of ["从周末到下周一去杭州玩两天", "从今晚到明天去杭州玩两天", "从这个周末到下周一去杭州"]) {
    assert.equal(withOrigin(query, selection), `出发地：江苏省 / 苏州市\n\n${query}`);
  }
  assert.equal(withOrigin("从天府机场到成都怎么玩", selection), "从天府机场到成都怎么玩");
  assert.equal(withOrigin("去杭州", null), "去杭州");
  assert.equal(withOrigin("", selection), "");
  assert.equal(withOrigin("去杭州", { provinceCode: "33", cityCode: "3205" }), "去杭州");
});

test("only valid complete origins persist; corrupt or unavailable storage is safe", () => {
  const prior = globalThis.window;
  const values = new Map();
  globalThis.window = { localStorage: { getItem: (key) => values.get(key) ?? null, setItem: (key, value) => values.set(key, value), removeItem: (key) => values.delete(key) } };
  try {
    const selection = { provinceCode: "32", cityCode: "3205" };
    rememberOrigin(selection);
    assert.deepEqual(readOrigin(), selection);
    rememberOrigin({ provinceCode: "33", cityCode: "" });
    assert.equal(readOrigin(), null);
    values.set("travel-origin-v1", '{"provinceCode":"foreign","cityCode":"Tokyo"}');
    assert.equal(readOrigin(), null);
    values.set("travel-origin-v1", "broken-json");
    assert.equal(readOrigin(), null);
    Object.defineProperty(globalThis.window, "localStorage", { get() { throw new Error("Storage denied"); } });
    assert.equal(readOrigin(), null);
    assert.doesNotThrow(() => rememberOrigin(selection));
  } finally {
    if (prior === undefined) delete globalThis.window;
    else globalThis.window = prior;
  }
});

test("32 destination ideas cover four themes and only fill matching editable requests", () => {
  assert.equal(destinationIdeas.length, 32);
  assert.equal(new Set(destinationIdeas.map((idea) => idea.id)).size, 32);
  for (const theme of destinationThemes) assert.equal(destinationIdeas.filter((idea) => idea.theme === theme).length, 8);
  for (const idea of destinationIdeas) {
    assert.ok(destinationPrompt(idea).includes(idea.name));
    assert.ok(destinationPrompt(idea).includes(idea.highlights));
    assert.ok(destinationPrompt(idea).includes("人数和日期还没确定"));
  }
});

test("every destination has two distinct local photos with matching credits and assets", () => {
  const manifest = JSON.parse(readFileSync(new URL("../data/destination-photos.json", import.meta.url), "utf8"));
  const credits = readFileSync(new URL("../../public/images/recommendations/credits.html", import.meta.url), "utf8");
  const photos = manifest.photos;
  assert.equal(photos.length, 64);
  assert.equal(new Set(photos.map((photo) => photo.source)).size, 64);
  assert.deepEqual(Object.keys(destinationPhotos).sort(), destinationIdeas.map((idea) => idea.id).sort());
  for (const idea of destinationIdeas) {
    const pair = destinationPhotos[idea.id];
    assert.equal(pair.length, 2);
    assert.notEqual(pair[0].image640, pair[1].image640);
    for (const photo of pair) {
      const credit = photos.find((item) => item.id === photo.id);
      assert.ok(credit, `Missing attribution: ${photo.id}`);
      assert.equal(photo.destinationId, idea.id);
      assert.equal(credit.city, idea.name);
      assert.equal(credit.place, photo.place);
      assert.ok(credit.author && credit.changes);
      assert.match(credit.source, /^https:\/\/commons\.wikimedia\.org\/wiki\/File:/);
      assert.match(credit.license, /^CC(?: BY(?:-SA)? [234]\.\d|0 1\.0)$/);
      assert.match(credit.licenseUrl, /^https:\/\/creativecommons\.org\//);
      assert.ok(credits.includes(`id="${photo.id}"`));
      for (const field of ["image320", "image640"]) {
        assert.equal(photo[field], credit[field]);
        assert.match(photo[field], /^\/images\/(recommendations|destinations)\/[a-z0-9-]+-(320|640)\.webp$/);
        const bytes = readFileSync(new URL(`../../public${photo[field]}`, import.meta.url));
        assert.equal(bytes.subarray(0, 4).toString("ascii"), "RIFF");
        assert.equal(bytes.subarray(8, 12).toString("ascii"), "WEBP");
        assert.ok(bytes.includes(Buffer.from(credit.source)), `Missing embedded source: ${photo[field]}`);
      }
    }
  }
});


test("system map places are independent of activity titles and retain day filters", () => {
  const itinerary = normalizeAgentItinerary({ request_summary: { destination: "西安" }, days: [{date: "第1天",items:[{title:"游览城墙与大雁塔",geo:null}]}], map_places: [{id:"wall",name:"西安城墙",geo:{lng:108.94,lat:34.25},coordinate_system:"GCJ-02",day_indexes:[0]},{id:"tower",name:"大雁塔",geo:{lng:108.96,lat:34.21},day_indexes:[0]}], map_pending:["兵马俑"] });
  const entries = itineraryMapEntries(itinerary);
  assert.deepEqual(entries.slice(0,2).map((entry) => entry.title), ["西安城墙","大雁塔"]);
  assert.equal(entries.filter((entry) => isValidGeo(entry.geo)).length, 2);
  assert.equal(entries[0].coordinateSystem, "GCJ-02");
  assert.equal(entries[2].title, "兵马俑");
});

test("route-level fare is the aggregate fare and is not summed with segment fares", () => {
  const itinerary = normalizeAgentItinerary({ transport:[{fare_cny:5,day_index:1,route_steps:[{fare_cny:3},{fare_cny:2}]}] });
  assert.equal(itinerary.transport[0].cost, 5);
  assert.equal(itinerary.transport[0].dayIndex, 1);
});

test("GCJ fallback conversion moves domestic points and leaves overseas points unchanged", () => {
  const result = gcj02ToWgs84({longitude:116.397,latitude:39.908});
  assert.ok(Math.abs(result.longitude - 116.390755) < .00005);
  assert.ok(Math.abs(result.latitude - 39.906596) < .00005);
  const overseas = {longitude:-74,latitude:40};
  assert.deepEqual(gcj02ToWgs84(overseas),overseas);
});

test("normalization honors custom_title and retains sourceCallId/sourceTool on day items", () => {
  const itinerary = normalizeAgentItinerary({
    custom_title: "我的专属杭州行",
    title: "杭州3日游",
    request_summary: { destination: "杭州" },
    days: [{ date: "2026-11-01", items: [{ title: "西湖", source: { kind: "tool", tool: "data__amap_poi", evidence_id: "call_poi_1" } }] }],
  });
  assert.equal(itinerary.title, "我的专属杭州行");
  assert.equal(itinerary.days[0].items[0].sourceCallId, "call_poi_1");
  assert.equal(itinerary.days[0].items[0].sourceTool, "data__amap_poi");
});

test("completion queues immediate re-check when run_end arrives while poll is in flight", async () => {
  let reads = 0;
  let releaseFirst;
  const firstPoll = new Promise((resolve) => { releaseFirst = resolve; });
  let completed;
  const done = new Promise((resolve) => { completed = resolve; });
  const watcher = watchRunCompletion(
    async () => {
      reads += 1;
      if (reads === 1) return firstPoll;
      return { status: "submitted", answer: "第二轮立即拉到" };
    },
    (record) => completed(record),
    assert.fail,
    5_000,
  );
  try {
    watcher.check();
    assert.equal(reads, 1);
    watcher.check(); // simulates run_end arriving while first poll is in flight
    releaseFirst({ status: "running" });
    const result = await done;
    assert.equal(reads, 2);
    assert.equal(result.answer, "第二轮立即拉到");
  } finally {
    watcher.stop();
  }
});
