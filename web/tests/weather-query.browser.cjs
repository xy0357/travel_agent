async (page) => {
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const clone = value => JSON.parse(JSON.stringify(value));
  const fixture = (destination = "杭州") => ({
    answer: `${destination}天气局部查询测试`,
    request_summary: { destination, travelers: 2, budget_cny: 900, start_date: "2026-11-14", end_date: "2026-11-15" },
    days: [{ date: "2026-11-14", weather: null, items: [{ title: "西湖慢游", time_slot: "09:00-11:00", duration_min: 120, place_ids: ["lake"], source: { kind: "inference" } }] },
      { date: "2026-11-15", weather: null, items: [{ title: "外滩散步", time_slot: "09:00-11:00", place_ids: ["bund"], source: { kind: "inference" } }] }],
    map_places: [{ id: "lake", name: "西湖", geo: { lng: 120.15, lat: 30.25 }, coordinate_system: "WGS84", day_indexes: [0], source: { kind: "tool" } },
      { id: "bund", name: "外滩", geo: { lng: 121.49, lat: 31.24 }, coordinate_system: "WGS84", day_indexes: [1], source: { kind: "tool" } }],
    transport: [{ from_name: "酒店", to_name: "西湖", mode: "walk", summary: "原交通内容", source: { kind: "inference" } }],
    budget_estimate: { total_cny: 800, breakdown: [{ item: "餐饮", amount_cny: 800 }] }, unconfirmed: [],
  });
  let raw = fixture();
  const other = fixture("上海");
  const before = clone(raw);
  let mode = "conflict", weatherCalls = 0, release = null, received = null;
  const waitForRequest = () => new Promise(resolve => { received = resolve; });
  await page.route("**/api/**", async route => {
    const request = route.request(), path = new URL(request.url()).pathname;
    const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", label: "离线模型", model: "fixture", configured: true }] });
    if (path === "/api/capabilities") return json({ modules: [] });
    if (path === "/api/sessions") return json({ sessions: [{ session_id: "s-weather", title: "杭州天气验收", latest_run_id: "weather" }, { session_id: "s-other", title: "上海天气验收", latest_run_id: "other" }] });
    if (path === "/api/runs") return json({ runs: [] });
    if (path.endsWith("/research")) {
      const body = request.postDataJSON();
      if (body.action === "versions") return json({ revision: "current-revision", versions: [] });
      check(body.action === "weather", "Daily query must only use the weather action");
      check(body.day_index === 0 && body.date === "2026-11-14" && body.place_id === "lake", "Weather request must identify its own day and place");
      check(body.base_revision === "current-revision" && /^[a-f0-9]{32}$/.test(body.request_id), "Weather query must carry the current revision and idempotency id");
      check(body.categories === undefined, "Weather query must not request rail or hotel categories");
      weatherCalls++;
      if (received) { received(); received = null; }
      if (mode === "conflict") return json({ error: { code: "VERSION_CHANGED", message: "行程已有更新，请刷新后重试天气查询。" } }, 409);
      if (mode === "failed") return json({ error: { code: "WEATHER_UNAVAILABLE", message: "该日天气暂不可用，请稍后重试。" } }, 502);
      if (mode === "held") {
        const late = clone(raw);
        late.days[0].weather = { text: "过期响应天气", source: { kind: "tool" } };
        await new Promise(resolve => { release = resolve; });
        return json({ run_id: "weather", itinerary: late, applied: true, revision: "late" }).catch(() => {});
      }
      raw.days[0].weather = { text: "晴", place_id: "lake", temp_min: 18, temp_max: 26, source: { kind: "tool", tool: "open_meteo__weather_forecast", retrieved_at: "2026-11-12T01:00:00Z" } };
      return json({ run_id: "weather", itinerary: clone(raw), applied: true, revision: "weather-revision" });
    }
    if (path.endsWith("/itinerary")) return json(path.includes("/other/") ? other : raw);
    if (path === "/api/runs/weather" || path === "/api/runs/other") {
      const isOther = path.endsWith("other"), trip = isOther ? other : raw;
      return json({ run_id: isOther ? "other" : "weather", session_id: isOther ? "s-other" : "s-weather", query: isOther ? "上海天气验收" : "杭州天气验收", status: "submitted", answer: trip.answer, itinerary: trip, events: [], created_at: "2026-11-12T00:00:00Z" });
    }
    return json({ error: "Offline fixture endpoint absent" }, 404);
  });
  await page.setViewportSize({ width: 1280, height: 960 });
  await page.goto("http://127.0.0.1:5173");
  if (!(await page.locator(".sidebar").isVisible())) await page.getByRole("button", { name: "打开历史导航" }).click();
  await page.locator(".session-item").filter({ hasText: "杭州天气验收" }).click();
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  await page.getByRole("tab", { name: "逐日", exact: true }).click();
  const timing = page.locator("#trip-day-0 .day-item-time").first();
  check((await timing.textContent()).includes("建议上午") && (await timing.textContent()).includes("约120分钟"), "Flexible visits must show a suggested period and approximate duration");
  check(await timing.evaluate(node => node.scrollWidth <= node.clientWidth), "Approximate duration must fit the timing column");
  const first = page.locator(".day-weather-query").first();
  check(await page.getByText("天气待查询，可自行查询", { exact: true }).count() === 2, "Null weather must be visible without hiding the itinerary");
  await first.getByRole("button", { name: "查询天气", exact: true }).click();
  await first.getByRole("alert").filter({ hasText: "行程已有更新" }).waitFor();
  check(raw.days[0].weather === null, "Version conflicts must preserve original weather");
  mode = "failed";
  await first.getByRole("button", { name: "查询天气", exact: true }).click();
  await first.getByRole("alert").filter({ hasText: "该日天气暂不可用" }).waitFor();
  mode = "held";
  const started = waitForRequest();
  await first.getByRole("button", { name: "查询天气", exact: true }).evaluate(button => { button.click(); button.click(); });
  await started;
  check(weatherCalls === 3, "Repeated clicks must not start duplicate weather requests");
  await first.getByRole("button", { name: "取消查询", exact: true }).click();
  const releaseCancelled = release;
  mode = "success";
  await first.getByRole("button", { name: "查询天气", exact: true }).click();
  await first.getByText("晴 · 18–26°C", { exact: true }).waitFor();
  releaseCancelled();
  check(await page.getByText("过期响应天气", { exact: true }).count() === 0, "Cancelled responses must not replace the newer result");
  check(raw.days[1].weather === null && JSON.stringify(raw.transport) === JSON.stringify(before.transport) && JSON.stringify(raw.budget_estimate) === JSON.stringify(before.budget_estimate), "Updating weather must preserve other dates, transport and budget");
  check(await first.getByText(/天气资料获取于/).count() === 1, "A successful weather result must expose its query time");
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  await page.screenshot({ path: `${outDir}/weather-query-1280.png` });
  mode = "held";
  const switchStarted = waitForRequest();
  await first.getByRole("button", { name: "查询天气", exact: true }).click();
  await switchStarted;
  await page.locator(".session-item").filter({ hasText: "上海天气验收" }).click();
  release();
  if (await page.getByRole("button", { name: "查看行程详情", exact: true }).count()) await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  await page.getByRole("tab", { name: "逐日", exact: true }).click();
  check(await page.getByText("过期响应天气", { exact: true }).count() === 0, "Switching runs must discard the previous run's pending result");
  check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Weather controls must fit the desktop viewport");
  check(errors.length === 0, errors.join("; "));
  return { passed: true, weatherCalls, realModelCalls: 0 };
}
