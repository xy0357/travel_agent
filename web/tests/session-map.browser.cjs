async (page) => {
  const liveAmap = process.env.AMAP_LIVE_TEST === "1";
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const errors = [];
  const amapResponses = [];
  const amapFailures = [];
  const amapErrorCodes = [];
  page.on("pageerror", (error) => errors.push({ name: error.name, message: error.message.slice(0, 120), stack: error.stack.split("\n").slice(0, 5).map((line) => line.replace(/https?:\/\/[^\s)]+/g, (url) => { try { const parsed = new URL(url); return `${parsed.origin}${parsed.pathname}`; } catch { return "[external]"; } })) }));
  page.on("response", (response) => {
    const host = new URL(response.url()).hostname;
    if (host.endsWith(".amap.com") || host.endsWith(".autonavi.com")) amapResponses.push({ host, status: response.status() });
  });
  page.on("requestfailed", (request) => {
    const host = new URL(request.url()).hostname;
    if (host.endsWith(".amap.com") || host.endsWith(".autonavi.com")) amapFailures.push({ host, error: request.failure()?.errorText ?? "failed" });
  });
  page.on("console", (message) => {
    if (message.type() !== "error") return;
    const code = message.text().match(/INVALID_USER_KEY|INVALID_USER_SCODE|USERKEY_PLAT_NOMATCH|USERKEY_PLAT_NOMATCH|10001|10002|10003|10005|10006|10007|10008|10009/);
    if (code) amapErrorCodes.push(code[0]);
  });
  const image = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aDsYAAAAASUVORK5CYII=", "base64");
  let posts = 0;
  let pendingMap;
  let resumed = false;
  const fixture = (destination) => ({
    answer: `${destination}离线最终行程`,
    request_summary: { destination, start_date: "2026-11-01", end_date: "2026-11-01", travelers: 2 },
    days: [{ date: "2026-11-01", items: [{ title: `${destination}景点`, time_slot: "09:00-10:00", source: { kind: "inference" } }] }],
    map_places: [
      { id: "p1", name: `${destination}地点一`, geo: { lng: 120.15, lat: 30.24 }, coordinate_system: "GCJ-02", day_indexes: [0] },
      { id: "p2", name: `${destination}地点二`, geo: { lng: 120.16, lat: 30.25 }, coordinate_system: "GCJ-02", day_indexes: [0] },
    ],
    transport: [{ from_name: "地点一", to_name: "地点二", mode: "walking", route_geometry: "120.15,30.24;120.16,30.25", source: { kind: "tool", tool: "data__amap_route" } }],
    unconfirmed: [],
    transport_coverage: [{ id: "return-pending", day_index: 0, from_name: destination, to_name: "深圳", status: "pending", reason: "返程班次待核验" }],
  });
  const records = Object.fromEntries(["a", "b", "empty", "running"].map((id) => {
    const destination = { a: "厦门", b: "桂林", empty: "大理", running: "杭州" }[id];
    return [id, { run_id: id, session_id: `s-${id}`, query: `${destination}合成${id}`, destination_hint: destination,
      status: id === "running" ? "running" : "submitted", answer: id === "running" ? "" : `${destination}离线最终行程`,
      itinerary: id === "empty" || id === "running" ? null : fixture(destination),
      events: [], created_at: "2026-10-15T00:00:00Z", model_profile: "fixture" }];
  }));
  records.a.itinerary.transport = [];
  if (!liveAmap) await page.addInitScript(() => {
    window.__amapCalls = [];
    class FakeMap {
      constructor(element, options) {
        this.element = element;
        this.center = options.center;
        this.zoom = options.zoom;
        const surface = document.createElement("div");
        surface.className = "fake-amap-map";
        surface.textContent = "高德 JS 地图测试画布";
        element.append(surface);
        window.__amapCalls.push({ type: "create", options });
      }
      add(overlays) { window.__amapCalls.push({ type: "add", kinds: overlays.map((overlay) => overlay.kind) }); }
      remove() {}
      destroy() { this.element.replaceChildren(); }
      getCenter() { return { getLng: () => this.center[0], getLat: () => this.center[1] }; }
      getZoom() { return this.zoom; }
      setZoomAndCenter(zoom, center) { this.zoom = zoom; this.center = center; }
      setCenter(center) { this.center = center; }
      setZoom(zoom) { this.zoom = zoom; }
      setFitView() {}
      on() {}
      off() {}
      resize() {}
    }
    class FakeOverlay { constructor(options) { this.options = options; this.kind = this.constructor.name; } on() {} }
    window.AMap = {
      Map: FakeMap,
      Pixel: class FakePixel { constructor(x, y) { this.x = x; this.y = y; } },
      Marker: class FakeMarker extends FakeOverlay {},
      Polyline: class FakePolyline extends FakeOverlay {},
    };
    const realFetch = window.fetch.bind(window);
    window.fetch = (input, options) => {
      // Force a late reply even after unmount to exercise the parent run gate.
      const url = typeof input === "string" ? input : input.url;
      return realFetch(input, url.includes("/runs/a/map") ? { ...options, signal: undefined } : options);
    };
  });
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", label: "离线模型", model: "fixture", configured: true }] });
    if (path === "/api/capabilities") return json({ modules: [] });
    if (path === "/api/sessions") return json({ sessions: Object.values(records).map((r) => ({ session_id: r.session_id, title: r.query, latest_run_id: r.run_id })) });
    if (path === "/api/runs") {
      if (request.method() === "POST") { posts++; return json({ error: "Resume must not create a task" }, 500); }
      return json({ runs: [] });
    }
    if (path === "/api/maps/config") return liveAmap ? route.continue() : json({ js_available: true, ["js_api_key"]: "browser-test-key", ["js_security_code"]: "browser-test-code", preview_available: true, center: { longitude: 120.15, latitude: 30.24 } });
    if (path === "/api/maps/preview") return route.fulfill({ contentType: "image/png", body: image });
    if (path === "/api/runs/a/map") { pendingMap = route; return; }
    if (path === "/api/runs/running/events") {
      resumed = true;
      return route.fulfill({ contentType: "text/event-stream", body: 'event: model_fallback\ndata: {"event":"model_fallback","label":"本地模型故障，切换云端模型","model":"fixture-cloud","status":"warning"}\n\nevent: run_end\ndata: {"event":"run_end","status":"submitted"}\n\n' });
    }
    if (path.endsWith("/itinerary")) {
      const record = records[path.split("/")[3]];
      return record?.itinerary ? json(record.itinerary) : json({ error: "NOT_READY" }, 409);
    }
    const id = path.split("/")[3];
    if (records[id]) return json(id === "running" && resumed ? { ...records.running, status: "submitted", answer: "杭州离线恢复完成", itinerary: fixture("杭州"), events: [{ event: "model_fallback", model: "fixture-cloud" }, { event: "run_end", status: "submitted" }] } : records[id]);
    return json({ error: "Offline fixture has no such endpoint" }, 404);
  });
  await page.route("https://tile.openstreetmap.org/**", (route) => route.fulfill({ contentType: "image/png", body: image }));
  for (const width of [1440, 1280]) {
    await page.setViewportSize({ width, height: 960 });
    await page.goto("http://127.0.0.1:5173");
    resumed = false;
    const history = async (label) => {
      if (!(await page.locator(".sidebar").isVisible())) await page.getByRole("button", { name: "打开历史导航" }).click();
      await page.locator(".session-item").filter({ hasText: label }).click();
    };
    await history("厦门合成a");
    await page.getByRole("button", { name: "打开行程地图" }).click();
    await page.waitForFunction(() => document.querySelector(".map-repair-bar")?.textContent.includes("正在核验"));
    await page.keyboard.press("Escape");
    await history("桂林合成b");
    await page.locator(".trip-summary h2").filter({ hasText: "桂林" }).waitFor();
    check(Boolean(pendingMap), "A map repair should have been requested");
    await pendingMap.fulfill({ contentType: "application/json", body: JSON.stringify({ itinerary: fixture("厦门迟到数据") }) });
    await page.waitForTimeout(150);
    check(await page.locator(".trip-summary h2").textContent() === "桂林", "Late A map reply must not replace B");
    check(!(await page.locator(".answer-copy").allTextContents()).join("").includes("厦门迟到数据"), "Late map reply must not replace B answer");
    await page.getByRole("button", { name: "打开行程地图" }).click();
    if (liveAmap) {
      const ready = await page.waitForFunction(() => Boolean(window.AMap) && document.querySelectorAll(".amap-itinerary-marker").length === 2, { timeout: 15_000 }).then(() => true).catch(() => false);
      if (!ready) {
        const pageState = await page.evaluate(() => ({ amapGlobal: Boolean(window.AMap), markers: document.querySelectorAll(".amap-itinerary-marker").length, canvases: document.querySelectorAll(".amap-js-viewport canvas").length, mapStatus: document.querySelector(".map-repair-bar")?.textContent ?? "" }));
        console.log(`[AMAP_LIVE_DIAGNOSTICS] ${JSON.stringify({ pageState, amapResponses, amapFailures, amapErrorCodes, errors })}`);
        check(false, "Live AMap JS API did not create the expected map markers");
      }
      check(await page.locator(".amap-js-viewport canvas").count() > 0, "Live JS API should render a map canvas");
    } else {
      await page.locator(".fake-amap-map").waitFor();
      check(await page.evaluate(() => window.__amapCalls.some((call) => call.type === "add" && call.kinds.filter((kind) => kind === "FakeMarker").length === 2)), "JS map should render the confirmed itinerary markers");
      check(await page.evaluate(() => window.__amapCalls.some((call) => call.type === "add" && call.kinds.includes("FakePolyline"))), "JS map should render the verified route geometry");
    }
    await page.getByText("查看待补全交通", { exact: true }).click();
    check(await page.locator(".map-coverage-pending").textContent().then((value) => value.includes("返程班次待核验")), "Pending transport must remain visible");
    check((await page.locator(".itinerary-map-canvas").boundingBox()).height >= 200, "Coverage list must leave usable map space");
    await page.getByRole("button", { name: "OSM", exact: true }).click();
    check(await page.locator(".amap-preview").count() === 0, "Selecting OSM must remove AMap image");
    check(await page.locator(".osm-map-tile").count() > 0, "OSM must render actual tiles");
    await page.getByRole("button", { name: "高德", exact: true }).click();
    if (liveAmap) await page.waitForFunction(() => Boolean(window.AMap) && document.querySelectorAll(".amap-itinerary-marker").length === 2, { timeout: 30_000 });
    else await page.locator(".fake-amap-map").waitFor();
    await page.keyboard.press("Escape");
    await history("大理合成empty");
    await page.locator(".conversation-header h1").filter({ hasText: "大理" }).waitFor();
    check(await page.locator(".trip-summary").count() === 0, "A history without an itinerary must not keep the previous one");
    await history("杭州合成running");
    await page.locator(".answer-copy").filter({ hasText: "杭州离线恢复完成" }).waitFor({ timeout: 15_000 });
    check(resumed, "Running history must reconnect to SSE");
    check(await page.getByRole("button", { name: "停止规划" }).count() === 0, "Restored run must reach its terminal controls");
    await page.getByRole("region", { name: "执行进度", exact: true }).waitFor();
    check(await page.locator(".timeline-event").filter({ hasText: /切换云端模型/ }).count() > 0, "Fallback event must be visible");
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Desktop result must not overflow");
  }
  check(posts === 0, "Restoring history must not resubmit any task");
  check(errors.length === 0, errors.join("; "));
  return { passed: true, posts, realModelCalls: 0 };
}
