async (page) => {
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const clone = value => JSON.parse(JSON.stringify(value));
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  let raw = {
    answer: "成都本段查询验收", request_summary: { destination: "成都", travelers: 3, budget_cny: 4000 },
    days: [{ date: "2026-11-21", weather: null, items: [{ title: "人民公园（鹤鸣茶社喝茶）", time_slot: "10:00-12:00", duration_min: 120, source: { kind: "inference" } }] }],
    map_places: [{ id: "park", name: "人民公园", day_indexes: [0], geo: { lng: 104.058, lat: 30.659 }, source: { kind: "tool" } }],
    map_pending: ["鹤鸣茶社"],
    place_coverage: [
      { name: "人民公园", parent_name: null, status: "verified", place_id: "park", day_indexes: [0], required: true },
      { name: "鹤鸣茶社", parent_name: "人民公园", status: "pending", place_id: null, day_indexes: [0], required: false },
    ],
    transport: [{ mode: "self_arranged", status: "self_arranged", from_name: "人民公园", to_name: "成都东站", day_index: 0, departure_window: "14:00-16:00", arrival_deadline: "16:00", source: { kind: "inference" } },
      { mode: "rail", status: "verified", from_name: "成都东站", to_name: "重庆西站", summary: "固定真实班次保留", source: { kind: "tool" } }],
    transport_coverage: [{ id: "local-edge", day_index: 0, date: "2026-11-21", kind: "departure", from_name: "人民公园", to_name: "成都东站", mode: "transit", status: "self_arranged", departure_window: "14:00-16:00", arrival_deadline: "16:00" },
      { id: "rail-edge", day_index: 0, date: "2026-11-21", kind: "intercity", from_name: "成都东站", to_name: "重庆西站", mode: "rail", status: "verified" }],
    budget_estimate: { total_cny: 2000, breakdown: [{ item: "预算保留", amount_cny: 2000 }] }, unconfirmed: [],
  };
  const original = clone(raw);
  let mode = "conflict", routeCalls = 0, release, received;
  const started = () => new Promise(resolve => { received = resolve; });
  await page.route("**/api/**", async route => {
    const request = route.request(), path = new URL(request.url()).pathname;
    const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", label: "离线模型", model: "fixture", configured: true }] });
    if (path === "/api/capabilities") return json({ modules: [] });
    if (path === "/api/sessions") return json({ sessions: [{ session_id: "s-route", title: "成都交通验收", latest_run_id: "route-test" }] });
    if (path === "/api/runs") return json({ runs: [] });
    if (path.endsWith("/research")) {
      const body = request.postDataJSON();
      if (body.action === "versions") return json({ revision: "current", versions: [] });
      check(body.action === "route", "Route lookup must never request a full plan or weather");
      check(body.leg_id === "local-edge" && body.day_index === 0 && body.date === "2026-11-21", "Route lookup must name its exact target");
      check(body.base_revision === "current" && /^[a-f0-9]{32}$/.test(body.request_id), "Current version and request id are required");
      check(body.mode === "driving", "Selected transport mode must reach the server");
      routeCalls++;
      received?.(); received = null;
      if (mode === "conflict") return json({ error: { code: "VERSION_CHANGED", message: "行程已有更新，请刷新后重试。" } }, 409);
      if (mode === "failed") return json({ error: { code: "ROUTE_UNAVAILABLE", message: "本段路线暂未查到，可自行安排或稍后重试。" } }, 502);
      if (mode === "held") {
        const late = clone(raw);
        late.transport[0].summary = "取消后的旧路线";
        await new Promise(resolve => { release = resolve; });
        return json({ run_id: "route-test", itinerary: late, applied: true }).catch(() => {});
      }
      raw = clone(raw);
      raw.transport[0] = { ...raw.transport[0], mode: "driving", status: "verified", summary: "本段真实驾车路线约32分钟", duration_min: 32, source: { kind: "tool", tool: "data__amap_route", evidence_id: "queried-route" } };
      raw.transport_coverage[0].status = "verified";
      return json({ run_id: "route-test", itinerary: clone(raw), applied: true, notes: [], conflicts: [{ message: "实际接驳耗时增加，请提前出发并保留到站缓冲。" }] });
    }
    if (path.endsWith("/itinerary")) return json(raw);
    if (path === "/api/runs/route-test") return json({ run_id: "route-test", session_id: "s-route", query: "成都交通验收", status: "submitted", answer: raw.answer, itinerary: raw, events: [] });
    return json({ error: { code: "NOT_FOUND", message: "Offline fixture endpoint absent" } }, 404);
  });
  await page.setViewportSize({ width: 1280, height: 960 });
  await page.goto("http://127.0.0.1:5173");
  if (!(await page.locator(".sidebar").isVisible())) await page.getByRole("button", { name: "打开历史导航" }).click();
  await page.locator(".session-item").filter({ hasText: "成都交通验收" }).click();
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  const places = page.getByRole("region", { name: "地点核验情况" });
  await places.waitFor();
  check(await places.getByText("人民公园 · 必去", { exact: true }).count() === 1, "Parent landmark stays individually visible");
  check(await places.getByText("人民公园 · 鹤鸣茶社", { exact: true }).count() === 1, "Child place keeps a separate status");
  check(await places.getByText("已定位", { exact: true }).count() === 1 && await places.getByText("待定位", { exact: true }).count() === 1, "Parent proof must not verify the child");
  await page.getByRole("tab", { name: "交通", exact: true }).click();
  const lookup = page.getByRole("region", { name: "人民公园到成都东站路线查询" });
  await lookup.waitFor();
  check(await page.getByRole("button", { name: "查询本段路线", exact: true }).count() === 1, "Intercity trains cannot use the local route lookup");
  await lookup.getByRole("combobox").selectOption("driving");
  await lookup.getByRole("button", { name: "查询本段路线", exact: true }).click();
  await lookup.getByRole("alert").filter({ hasText: "行程已有更新" }).waitFor();
  mode = "failed";
  await lookup.getByRole("button", { name: "查询本段路线", exact: true }).click();
  await lookup.getByRole("alert").filter({ hasText: "本段路线暂未查到" }).waitFor();
  mode = "held";
  const began = started();
  await lookup.getByRole("button", { name: "查询本段路线", exact: true }).evaluate(button => { button.click(); button.click(); });
  await began;
  check(routeCalls === 3, "Double clicks must share one active request");
  await lookup.getByRole("button", { name: "取消查询", exact: true }).click();
  const cancelled = release;
  mode = "success";
  await lookup.getByRole("button", { name: "查询本段路线", exact: true }).click();
  await page.getByText("本段真实驾车路线约32分钟", { exact: true }).waitFor();
  await lookup.getByRole("status").filter({ hasText: "实际接驳耗时增加" }).waitFor();
  cancelled();
  check(await page.getByText("取消后的旧路线", { exact: true }).count() === 0, "Cancelled stale results must not replace current results");
  check(JSON.stringify(raw.days) === JSON.stringify(original.days) && JSON.stringify(raw.transport[1]) === JSON.stringify(original.transport[1]) && JSON.stringify(raw.budget_estimate) === JSON.stringify(original.budget_estimate), "Other schedules, trains and budget must remain unchanged");
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  await page.screenshot({ path: `${outDir}/route-query-1280.png` });
  await page.setViewportSize({ width: 1024, height: 850 });
  check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Route controls fit the compact desktop viewport");
  await page.screenshot({ path: `${outDir}/route-query-1024.png` });
  check(errors.length === 0, errors.join("; "));
  return { passed: true, routeCalls, realModelCalls: 0 };
}
