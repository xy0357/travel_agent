async (page) => {
  const check = (ok, message) => { if (!ok) throw new Error(message); };
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const itinerary = { answer: "此行程为离线测试资料，不代表实时旅行建议。", request_summary: { destination: "杭州", start_date: "2026-11-01", end_date: "2026-11-02", travelers: 2, budget: 3000 }, days: [
    { date: "2026-11-01", items: [{ title: "西湖漫步", time_slot: "09:00-11:00", description: "沿湖散步，保留休息时间。", source: { kind: "inference" } }] },
    { date: "2026-11-02", items: [{ title: "浙江省博物馆", time_slot: "10:00-12:00", source: { kind: "inference" } }] }
  ], map_pending: ["西湖"], transport: [], unconfirmed: ["景区预约与返程班次待确认。"] };
  const record = { run_id: "desktop-trip", session_id: "desktop-session", status: "submitted", query: "杭州两天旅行", itinerary, answer: itinerary.answer, messages: [{ role: "user", content: "杭州两天旅行" }], events: [] };
  let saved = { revision: 0, updated_at: null, document: { tasks: [], expenses: [], notes: "" } };
  let conflict = false, puts = 0;
  await page.route("**/api/**", route => {
    const path = new URL(route.request().url()).pathname;
    const json = (value, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(value) });
    if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", label: "离线模型", configured: true }] });
    if (path === "/api/sessions") return json({ sessions: [{ session_id: record.session_id, title: record.query, latest_run_id: record.run_id }] });
    if (path === "/api/runs") return json({ runs: [record] });
    if (path === "/api/runs/desktop-trip") return json(record);
    if (path === "/api/runs/desktop-trip/workspace") {
      if (route.request().method() === "PUT") {
        puts++;
        if (conflict) { saved.revision++; return json({ error: { message: "其他页面已保存新版本，请先复制内容再重新载入。" } }, 409); }
        const body = route.request().postDataJSON();
        check(body.revision === saved.revision, "Revision must match");
        saved = { revision: saved.revision + 1, updated_at: "2026-10-20T08:00:00Z", document: body.document };
      }
      return json(saved);
    }
    return json({});
  });
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("http://127.0.0.1:5173", { waitUntil: "networkidle" });
  await page.getByRole("button", { name: "打开历史导航" }).click();
  await page.getByRole("button", { name: /杭州两天旅行/ }).click();
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  check(await page.getByRole("dialog").count() === 0, "Desktop trip is a workspace, not a modal");
  check((await page.locator(".desktop-trip-workspace").boundingBox()).width >= 1000, "Trip work must use desktop space");
  await page.getByRole("region", { name: "行前资料复核" }).waitFor();
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  await page.screenshot({ path: `${outDir}/desktop-workspace-overview.png` });
  await page.getByRole("tab", { name: "逐日", exact: true }).click();
  const dayNav = page.getByRole("navigation", { name: "选择行程日期" });
  await dayNav.waitFor();
  check(await dayNav.getByRole("link").count() === 2, "Days must be directly navigable");
  await page.getByRole("tab", { name: "准备", exact: true }).click();
  await page.getByRole("button", { name: "加入基础清单" }).click();
  await page.getByLabel("核对身份证件与出行日期", { exact: true }).check();
  await page.getByLabel("记下同伴偏好、集合安排或临时灵感").fill("同行人不吃辣，出发前核对集合位置。");
  for (const [label, amount] of [["湖边午餐", "10.10"], ["饮水", "0.20"]]) {
    await page.getByLabel("支出项目", { exact: true }).fill(label);
    await page.getByLabel("金额（元）", { exact: true }).fill(amount);
    await page.getByRole("button", { name: "记录支出", exact: true }).click();
  }
  await page.getByRole("button", { name: "保存修改", exact: true }).click();
  await page.getByText("已保存到这份行程。", { exact: true }).waitFor();
  check(saved.document.expenses.reduce((sum, row) => sum + row.amount_cents, 0) === 1030, "Money must use integer cents");
  await page.screenshot({ path: `${outDir}/desktop-workspace-preparation.png`, fullPage: true });
  await page.getByRole("tab", { name: "总览", exact: true }).click();
  await page.getByRole("tab", { name: "准备", exact: true }).click();
  check(await page.getByLabel("记下同伴偏好、集合安排或临时灵感").inputValue() === saved.document.notes, "Saved notes survive tab changes");
  conflict = true;
  await page.getByLabel("记下同伴偏好、集合安排或临时灵感").fill("不应被冲突丢弃的草稿");
  await page.getByRole("button", { name: "保存修改", exact: true }).click();
  await page.getByRole("alert").filter({ hasText: "其他页面已保存" }).waitFor();
  check(await page.getByLabel("记下同伴偏好、集合安排或临时灵感").inputValue() === "不应被冲突丢弃的草稿", "Conflict preserves draft");
  page.once("dialog", dialog => dialog.accept());
  await page.getByRole("button", { name: "重新载入", exact: true }).click();
  await page.waitForFunction(() => document.querySelector("#prep-notes")?.value.includes("同行人不吃辣"));
  check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "No desktop horizontal overflow");
  await page.getByRole("button", { name: "对话规划", exact: true }).click();
  check(await page.getByRole("main", { name: "对话与运行轨迹" }).isVisible(), "Returning to chat keeps the conversation");
  check(puts === 2 && errors.length === 0, errors.join("; "));
  return { passed: true, modelCalls: 0, writes: puts };
}
