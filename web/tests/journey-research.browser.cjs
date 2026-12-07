async (page) => {
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const errors = [];
  await page.addInitScript(() => { delete window.structuredClone; });
  page.on("pageerror", error => errors.push(error.message));
  let researchCalls = 0;
  const fixture = () => ({
    answer: "杭州旅行安排已完成", request_summary: { destination: "杭州", travelers: 2, budget_cny: 900, start_date: "2026-10-22", end_date: "2026-10-24" },
    days: [{ date: "2026-10-22", weather: { text: "原天气", source: { kind: "tool" } }, items: [{ title: "西湖慢游", place_ids: ["p1"], time_slot: "09:00-11:00", source: { kind: "tool" } }] }],
    map_places: [{ id: "p1", name: "西湖", geo: { lng: 120.15, lat: 30.25 }, coordinate_system: "GCJ-02", day_indexes: [0] }, { id: "p2", name: "酒店", geo: { lng: 120.16, lat: 30.26 }, coordinate_system: "GCJ-02", day_indexes: [0] }],
    transport: [{ from_name: "酒店", to_name: "西湖", from_place_id: "p2", to_place_id: "p1", mode: "transit", route_geometry: "120.16,30.26;120.15,30.25", source: { kind: "tool", tool: "data__amap_route" }, route_steps: [{ mode: "transit", from_name: "酒店", to_name: "西湖", route_name: "7路", duration_min: 18, instruction: "乘坐7路到达西湖。", source: { kind: "tool", tool: "data__amap_route" } }], alternatives: [{ mode: "transit", from_name: "酒店", to_name: "西湖", route_name: "27B路", duration_min: 20, instruction: "与主方案互为备选，二选一乘坐，不要与主方案连续乘坐。", source: { kind: "tool", tool: "data__amap_route" } }] }],
    budget_estimate: { total_cny: 800, breakdown: [{ item: "铁路", amount_cny: 800 }] }, unconfirmed: ["住宿预算与需求冲突：住宿预算晚数与行期不一致，预算不能视为通过核验。"],
    attraction_rules: [{ name: "测试景区规则", status: "current", note: "规则展示测试，非真实景区开放结论。", checked_at: "2026-10-15", source_url: "https://www.dpm.org.cn/Visit.html" }],
  });
  let raw = fixture();
  const hotel = { status: "ready", area: "西湖", fetched_at: "2026-10-15T01:00:00Z", notes: ["税费未确认；距离为近似值"], offers: [{ id: "123", name: "湖畔测试酒店", address: "杭州合成地址", distance_km: 1.2, room_name: "双床房", breakfast: "无早", cancellation: "不可取消", quote: { amount: 100 }, total_reference: 200 }] };
  await page.route("**/api/**", async route => {
    const request = route.request(), path = new URL(request.url()).pathname;
    const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", label: "离线模型", model: "fixture", configured: true }] });
    if (path === "/api/capabilities") return json({ modules: [] });
    if (path === "/api/sessions") return json({ sessions: [{ session_id: "s-research", title: "杭州住宿验收", latest_run_id: "research" }] });
    if (path === "/api/runs") return json({ runs: [] });
    if (path.endsWith("/research") && request.method() === "POST") {
      researchCalls++;
      const body = request.postDataJSON();
      if (body.action === "hotels") { check(body.rooms === 1, "Rooms must be explicitly selected"); raw.hotel_search = JSON.parse(JSON.stringify(hotel)); return json({ itinerary: raw }); }
      if (body.action === "select_hotel") { raw.hotel_search.selected_id = "123"; raw.budget_estimate = { total_cny: 1000, breakdown: [{ item: "铁路", amount_cny: 800 }, { item: "住宿", amount_cny: 200 }] }; return json({ itinerary: raw }); }
      if (body.action === "refresh") return json({ proposal_id: "a".repeat(32), base_revision: "old", changes: [{ category: "天气", before: [{ text: "原天气" }], after: [{ text: "晴", temp_min: 18, temp_max: 26 }] }], notes: ["旧行程仍保留"] });
      if (body.action === "apply") { raw.days[0].weather.text = "晴"; return json({ itinerary: raw }); }
      if (body.action === "versions") return json({ revision: "current", versions: [{ id: "a".repeat(32), created_at: "2026-10-15T02:00:00Z" }] });
      if (body.action === "restore") { raw.days[0].weather.text = "原天气"; return json({ itinerary: raw }); }
    }
    if (path.endsWith("/itinerary")) return json(raw);
    if (path === "/api/runs/research") return json({ run_id: "research", session_id: "s-research", query: "杭州住宿验收", status: "submitted", answer: raw.answer, itinerary: raw, events: [], created_at: "2026-10-15T00:00:00Z" });
    return json({ error: "Offline fixture endpoint absent" }, 404);
  });
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  for (const width of [1440, 1280]) {
    raw = fixture();
    await page.setViewportSize({ width, height: 960 });
    await page.goto("http://127.0.0.1:5173");
    if (!(await page.locator(".sidebar").isVisible())) await page.getByRole("button", { name: "打开历史导航" }).click();
    await page.locator(".session-item").filter({ hasText: "杭州住宿验收" }).click();
    await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
    await page.getByRole("tab", { name: "预算", exact: true }).click();
    await page.getByRole("button", { name: "查询住宿报价" }).click();
    await page.getByRole("heading", { name: "湖畔测试酒店" }).waitFor();
    await page.getByRole("button", { name: "以此估算住宿" }).click();
    await page.getByRole("button", { name: "已用于住宿估算" }).waitFor();
    await page.locator(".budget-total").filter({ hasText: "1,000" }).waitFor();
    check((await page.locator(".budget-total").textContent()).includes("1,000"), "Hotel amount must replace budget without doubling traveler count");
    check(await page.locator(".budget-row").filter({ hasText: "住宿" }).textContent() === "住宿¥200", "Corrected budget must show the lodging amount as its own breakdown item");
    check(await page.locator(".budget-bar.is-over").count() === 1, "An estimate above the requested budget must remain visibly over budget");
    check((await page.locator(".budget-note").textContent()).includes("已列费用超出 ¥100"), "The budget conflict must show the amount over the requested limit");
    await page.screenshot({ path: `${outDir}/hotels-${width}.png` });
    await page.getByRole("tab", { name: "逐日", exact: true }).click();
    await page.getByRole("link", { name: "在高德中查看地点" }).waitFor();
    check((await page.getByRole("link", { name: "在高德中查看地点" }).getAttribute("href")).startsWith("https://uri.amap.com/marker?"), "Each place needs a public navigation link");
    await page.getByRole("tab", { name: "交通", exact: true }).click();
    await page.getByRole("link", { name: "在高德中查询本段交通" }).waitFor();
    check((await page.getByRole("link", { name: "在高德中查询本段交通" }).getAttribute("href")).startsWith("https://uri.amap.com/navigation?"), "Resolved endpoints need a real navigation query");
    check(await page.getByText("备选方案（按所示起终点选择）").count() === 1, "Alternative route choices must be presented with their applicable endpoints");
    check(await page.getByText("27B路").count() === 1, "The alternate route returned by the map source must remain visible");
    check(await page.getByText("查询路线").count() >= 1, "Route provenance must use a readable source label");
    await page.screenshot({ path: `${outDir}/transport-alternatives-${width}.png` });
    await page.getByRole("tab", { name: "来源", exact: true }).click();
    await page.getByRole("link", { name: "查看官方来源" }).waitFor();
    check(await page.getByText(/住宿预算与需求冲突：住宿预算晚数与行期不一致/).count() === 1, "Lodging nights conflict must remain visible as unconfirmed");
    await page.getByRole("tab", { name: "总览", exact: true }).click();
    await page.getByRole("button", { name: "复核所选资料" }).click();
    await page.getByRole("button", { name: "采用本次资料" }).waitFor();
    check(raw.days[0].weather.text === "原天气", "Preview must not update the saved trip");
    await page.screenshot({ path: `${outDir}/refresh-${width}.png` });
    await page.getByRole("button", { name: "采用本次资料" }).click();
    await page.getByRole("button", { name: "版本记录" }).click();
    await page.getByRole("button", { name: "恢复操作前版本" }).click();
    await page.getByRole("button", { name: "复核所选资料" }).waitFor();
    check(raw.days[0].weather.text === "原天气", "Restore must recover the previous version");
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Desktop viewport should not overflow");
    await page.keyboard.press("Escape");
  }
  check(errors.length === 0, errors.join("; "));
  return { passed: true, researchCalls, realModelCalls: 0 };
}
