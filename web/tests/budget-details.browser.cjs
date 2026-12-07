async (page) => {
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const raw = {
    answer: "杭州预算明细验收", request_summary: { destination: "杭州", travelers: 2, budget_cny: 500 },
    budget_estimate: { total_cny: 600, breakdown: [{ id: "food", item: "餐饮", amount_cny: 600 }, { id: "ticket", item: "儿童门票", amount_cny: null }] },
    transport: [], days: [], map_places: [], unconfirmed: [],
    transport_coverage: [{ id: "return", date: "2026-11-20", day_index: 0, from_name: "西湖", to_name: "杭州东站", status: "pending" }],
    advisories: [{ code: "budget_line_provenance", line_id: "food", item: "餐饮", amount_cny: 600,
      status: "planning_estimate", calculation: "100元/人餐×6=600元", basis: "模型按每人每餐100元预留，非餐厅报价", sources: [] },
      { code: "local_transfer_manual_arrangement", managed_by: "manual_transfer_fallback", leg_id: "return", day_index: 0,
        date: "2026-11-20", from_name: "西湖", to_name: "杭州东站", recommended_mode: "公共交通或出租车",
        message: "起终点自行安排，具体路线、耗时、费用待确认" }],
  };
  const requests = [];
  await page.route("**/api/**", async route => {
    const path = new URL(route.request().url()).pathname;
    requests.push({ path, method: route.request().method() });
    const json = body => route.fulfill({ contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", label: "离线模型", model: "fixture", configured: true }] });
    if (path === "/api/capabilities") return json({ modules: [] });
    if (path === "/api/sessions") return json({ sessions: [{ session_id: "s-budget", title: "预算来源验收", latest_run_id: "budget" }] });
    if (path === "/api/runs") return json({ runs: [] });
    if (path === "/api/runs/budget/itinerary") return json(raw);
    if (path === "/api/runs/budget") return json({ run_id: "budget", session_id: "s-budget", query: "预算来源验收", status: "submitted", answer: raw.answer, itinerary: raw, events: [] });
    return json({});
  });
  await page.goto("http://127.0.0.1:5173");
  if (!(await page.locator(".sidebar").isVisible())) await page.getByRole("button", { name: "打开历史导航" }).click();
  await page.locator(".session-item").filter({ hasText: "预算来源验收" }).click();
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  await page.getByRole("tab", { name: "预算", exact: true }).click();
  await page.getByText("已知部分合计", { exact: true }).waitFor();
  check(await page.getByText("计算：100元/人餐×6=600元", { exact: true }).count() === 1, "Each estimate must show its formula");
  check(await page.getByText(/1 项尚未定价/).count() === 1, "Unknown cost must not be represented as zero");
  check(await page.getByText(/已列费用超出 ¥100/).count() === 1, "Budget overrun must stay visible");
  const food = page.locator(".budget-line").filter({ hasText: "餐饮" });
  await food.getByText("查看来源与限制", { exact: true }).click();
  check(
    (await food.locator(".budget-source-detail button.expandable-card-head").getAttribute("aria-expanded")) === "true" &&
    (await food.locator(".budget-source-detail .expandable-card-body").evaluate(node => node.classList.contains("is-open"))),
    "Budget source details must expand",
  );
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  await page.screenshot({ path: `${outDir}/budget-details-1440.png` });
  await page.getByRole("tab", { name: "交通", exact: true }).click();
  const manual = page.getByRole("region", { name: "待自行安排的接驳" });
  await manual.waitFor();
  check((await manual.textContent()).includes("杭州东站"), "Manual handoff must show its actual endpoint");
  check((await manual.textContent()).includes("到达时限待确认"), "Manual handoff must not fabricate a deadline");
  check(requests.every(request => request.method === "GET"), "Viewing budget and manual handoff must not invoke any model or travel tool");
  return { passed: true };
}
