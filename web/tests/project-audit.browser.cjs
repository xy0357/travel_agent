async (page) => {
  const check = (ok, message) => { if (!ok) throw new Error(message); };
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const itinerary = {
    answer: "离线界面合成数据，仅验证展示，不代表真实旅行建议。",
    request_summary: { destination: "杭州", start_date: "2026-11-01", end_date: "2026-11-02", travelers: 2 },
    days: [{ date: "2026-11-01", items: [{ title: "西湖（离线测试）", time_slot: "09:00-11:00", source: { kind: "inference" } }] }],
    transport: [{ status: "self_arranged", mode: "self_arranged", day_index: 0,
      from_name: "湖滨区域", to_name: "杭州东站", departure_window: "17:00-17:50", arrival_deadline: "17:50",
      recommended_mode: "出租车", summary: "自行衔接，路线和实际耗时由出行者确认。", source: { kind: "inference" } }],
    map_places: [], map_pending: ["西湖"], transport_coverage: [{ id: "self-arranged", day_index: 0,
      kind: "departure", from_name: "湖滨区域", to_name: "杭州东站", status: "self_arranged",
      departure_window: "17:00-17:50", arrival_deadline: "17:50", evidence_id: null }],
    budget_estimate: { total_cny: 800, breakdown: [{ item: "住宿合成估算", amount_cny: 800 }] }, unconfirmed: ["合成数据，待核验。"],
  };
  const record = { run_id: "audit-trip", session_id: "audit-session", query: "杭州核验测试", status: "submitted", itinerary, answer: itinerary.answer, issues: [], messages: [{ role: "user", content: "杭州核验测试" }], events: [], ended_at: "2026-10-20T05:00:00Z" };
  let flightPosts = 0;
  await page.route("**/api/**", route => {
    const url = new URL(route.request().url());
    const json = body => route.fulfill({ contentType: "application/json", body: JSON.stringify(body) });
    if (url.pathname === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", label: "离线测试", configured: true }] });
    if (url.pathname === "/api/sessions") return json({ sessions: Array.from({ length: 36 }, (_, i) => ({ session_id: i ? `session-${i}` : record.session_id, title: i ? `历史测试 ${i}` : "杭州核验测试", latest_run_id: record.run_id, updated_at: record.ended_at })) });
    if (url.pathname === "/api/runs") return json({ runs: [record] });
    if (url.pathname === "/api/runs/audit-trip") return json(record);
    if (url.pathname === "/api/flight-quotes") { if (route.request().method() === "POST") flightPosts++; return json({ configured: false, status: "not_configured", message: "当前未配置航班报价服务，机票费用保留待确认。" }); }
    if (url.pathname === "/api/capabilities") return json({ modules: [], checked_at: record.ended_at });
    return json({});
  });
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("http://127.0.0.1:5173", { waitUntil: "networkidle" });
  await page.getByRole("button", { name: "打开历史导航" }).click();
  await page.getByRole("button", { name: /杭州核验测试/ }).click();
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  for (const width of [1440, 1280]) {
    await page.setViewportSize({ width, height: 960 });
    await page.getByRole("tab", { name: "总览", exact: true }).click();
    await page.getByRole("region", { name: "资料核验进度" }).waitFor();
    await page.getByRole("button", { name: "查看交通路线核验情况" }).filter({ hasText: "0/1 段已核验 · 1 段自行衔接" }).waitFor();
    await page.getByRole("region", { name: "行前资料复核" }).waitFor();
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "No page-wide horizontal overflow");
    check(await page.evaluate(() => Boolean(document.querySelector('.evidence-coverage').compareDocumentPosition(document.querySelector('[aria-label="行前资料复核"]')) & Node.DOCUMENT_POSITION_FOLLOWING)), "Trip overview and evidence must precede revalidation controls");
    await page.screenshot({ path: `${outDir}/project-audit-overview-${width}.png` });
    await page.getByRole("tab", { name: "交通", exact: true }).click();
    await page.getByText("自行衔接 · 路线未核验", { exact: true }).waitFor();
    await page.getByText(/可用窗口：17:00-17:50.*到站截止：17:50/).waitFor();
    await page.getByText("耗时由出行者确认", { exact: true }).waitFor();
    await page.getByText("当前未配置航班报价服务，机票费用保留待确认。").waitFor();
    await page.screenshot({ path: `${outDir}/project-audit-transport-${width}.png` });
  }
  await page.getByRole("button", { name: "关闭行程详情", exact: true }).click();
  if (!(await page.locator(".sidebar").isVisible())) {
    await page.getByRole("button", { name: "打开历史导航", exact: true }).click();
  }
  const list = page.locator(".session-list");
  await list.hover();
  const before = await list.evaluate(element => element.scrollTop);
  await page.mouse.wheel(0, 400);
  await page.waitForFunction(initial => document.querySelector(".session-list").scrollTop > initial, before);
  await page.screenshot({ path: `${outDir}/project-audit-history-desktop.png` });
  check(flightPosts === 0, "Unconfigured flight source must not initiate a quote query");
  check(errors.length === 0, errors.join("; "));
  return { passed: true, engine: "Chromium", flightPosts };
}
