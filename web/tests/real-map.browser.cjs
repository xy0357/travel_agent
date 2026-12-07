async (page, itinerary) => {
  const check = (ok, message) => { if (!ok) throw new Error(message); };
  check(itinerary?.map_places?.length > 1, "Run the real destination data acceptance before this test");
  check(itinerary.transport.some(leg => leg.route_geometry), "Real source route geometry is required");
  const errors = [];
  const mapResponses = [];
  const mapFailures = [];
  page.on("response", response => {
    const host = new URL(response.url()).hostname;
    if (host.endsWith(".amap.com") || host.endsWith(".autonavi.com")) mapResponses.push({ host, status: response.status() });
  });
  page.on("requestfailed", request => {
    const host = new URL(request.url()).hostname;
    if (host !== new URL(page.url()).hostname) mapFailures.push({ host, error: request.failure()?.errorText });
  });
  page.on("pageerror", error => errors.push(error.name));
  const record = { run_id: "readonly-map", session_id: "readonly-map-session", status: "submitted",
    query: "西安地图验收副本，不修改原行程", itinerary, answer: itinerary.answer, issues: [], events: [], messages: [], ended_at: "2026-10-20T05:00:00Z" };
  await page.route("**/api/**", route => {
    const path = new URL(route.request().url()).pathname;
    const json = body => route.fulfill({ contentType: "application/json", body: JSON.stringify(body) });
    if (path.startsWith("/api/maps/")) return route.continue();
    if (path === "/api/models") return json({ default_profile: "readonly", models: [{ id: "readonly", label: "只读地图验收", configured: true }] });
    if (path === "/api/sessions") return json({ sessions: [{ session_id: record.session_id, title: "西安地图验收副本", latest_run_id: record.run_id }] });
    if (path === "/api/runs") return json({ runs: [record] });
    if (path === "/api/runs/readonly-map") return json(record);
    if (path === "/api/runs/readonly-map/map") return json({ itinerary });
    return json({});
  });
  await page.goto("http://127.0.0.1:5173", { waitUntil: "networkidle" });
  await page.getByRole("button", { name: "打开历史导航" }).click();
  await page.getByRole("button", { name: /西安地图验收副本/ }).click();
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  await page.getByRole("tab", { name: "地图", exact: true }).click();
  await page.waitForFunction(() => Boolean(window.AMap) && document.querySelectorAll(".amap-itinerary-marker").length > 1, { timeout: 40_000 });
  await page.locator('[data-amap-ready="true"]').waitFor({ timeout: 40_000 });
  await page.waitForTimeout(3000);
  check(await page.getByText(/处独立地点已定位/).count() === 1, "Map summary counts unique places");
  check(await page.getByText(/个日程点位已定位/).count() === 1, "Day ledger labels repeated visits separately");
  console.log("[REAL_MAP_NETWORK]", JSON.stringify({ mapResponses, mapFailures }));
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  for (const width of [1440, 1280]) {
    await page.setViewportSize({ width, height: 960 });
    await page.waitForTimeout(250);
    check(await page.locator(".amap-container canvas").count() > 0, "Real AMap SDK must provide a canvas");
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Real map must fit the viewport");
    check(await page.locator('.itinerary-map-canvas').evaluate(e => e.clientWidth >= 300), "Drawer map must keep a usable width");
    await page.screenshot({ path: `${outDir}/real-map-${width}.png` });
  }
  check(errors.length === 0, errors.join(", "));
  return { passed: true, source: "saved itinerary copy with freshly queried AMap evidence", places: itinerary.map_places.length,
    geometries: itinerary.transport.filter(leg => leg.route_geometry).length, modelCalls: 0, runsModified: false, physicalDevice: false };
}
