async (page) => {
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const errors = [];
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/retry-context-20261012/").replace(/[\\/]+$/, "");
  const results = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.emulateMedia({ reducedMotion: "reduce" });
  const query = "出发地：广东省 / 深圳市\n\n想去厦门玩3天，日期人数未定（离线测试）。";
  const itinerary = {
    request_summary: { destination: "厦门市", start_date: null, travelers: null },
    answer: "厦门候选方案（合成 UI 测试）：海边步行和鼓浪屿，日期人数待确认。",
    days: [1, 2, 3].map((day) => ({ date: `第${day}天`, items: [{ title: `厦门第${day}天（测试）`, time_slot: "09:00-10:00", tips: "离线合成活动", source: { kind: "inference" } }] })),
    transport: [], budget_estimate: null, unconfirmed: ["所有内容均为离线合成数据。"],
  };
  for (const [width, height, action] of [[1440, 960, "button"], [1280, 800, "typed"]]) {
    let posted;
    const record = {
      run_id: "legacy-wrong-retry", session_id: "xiamen-session", status: "failed", query,
      answer: "目的地不匹配：本次需求是厦门，返回方案却是重庆市。请按原需求重新规划。",
      destination_hint: "厦门", itinerary: null, issues: ["request_mismatch: destination"],
      messages: [{ role: "user", content: "重试" }], events: [],
    };
    await page.route("**/api/**", (route) => {
      const request = route.request();
      const path = new URL(request.url()).pathname;
      const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
      if (path === "/api/models") return json({ default_profile: "deepseek-chat", models: [{ id: "deepseek-chat", label: "离线测试模型", model: "fixture", configured: true }] });
      if (path === "/api/sessions") return json({ sessions: [{ session_id: "xiamen-session", title: query, latest_run_id: record.run_id }, { session_id: "other-session", title: "重庆三天（离线测试）", latest_run_id: "other-run" }] });
      if (path === "/api/runs") {
        if (request.method() === "POST") { check(!posted, "Retry must create exactly one task"); posted = request.postDataJSON(); return json({ run_id: "fixed-retry", session_id: "xiamen-session" }, 202); }
        return json({ runs: [record] });
      }
      if (path.endsWith("/events")) return route.fulfill({ contentType: "text/event-stream", body: 'event: run_end\ndata: {"event":"run_end","status":"submitted"}\n\n' });
      if (path.endsWith("/itinerary")) return path.includes(record.run_id) ? json({ error: { code: "DESTINATION_MISMATCH", message: "该行程与原始目的地不匹配" } }, 409) : json(itinerary);
      if (path === `/api/runs/${record.run_id}`) return json(record);
      if (path === "/api/runs/fixed-retry") return json({ ...record, run_id: "fixed-retry", status: "submitted", answer: itinerary.answer, itinerary, destination_hint: "厦门市", issues: [], events: [{ event: "run_end", status: "submitted" }] });
      return json({ error: { code: "NOT_FOUND", message: "Unexpected offline request" } }, 404);
    });
    await page.setViewportSize({ width, height });
    await page.goto("http://127.0.0.1:5173");
    if (!(await page.locator(".sidebar").isVisible())) await page.getByRole("button", { name: "打开历史导航" }).click();
    await page.getByRole("button", { name: /想去厦门玩3天/ }).click();
    await page.getByText(/本次需求是厦门，返回方案却是重庆市/).waitFor();
    check((await page.locator('.conversation-header h1').textContent()).includes("厦门"), "Quarantined result must use Xiamen title");
    check(await page.locator('.trip-summary').count() === 0, "Wrong Chongqing itinerary must not appear as usable");
    check(await page.locator('.conversation-header .status-failed').count() === 1, "Wrong destination must not say completed");
    if (action === "button") await page.getByRole("button", { name: "重试原需求" }).click();
    else {
      await page.getByRole("textbox", { name: "输入旅行需求" }).fill("重试");
      await page.getByRole("button", { name: "发送消息" }).click();
    }
    await page.locator('.message-assistant .answer-copy').filter({ hasText: "厦门候选方案（合成 UI 测试）" }).waitFor();
    check(posted.session_id === "xiamen-session" && posted.retry_run_id === record.run_id, "Retry must target the viewed run in its own session");
    check(posted.model_profile === "deepseek-chat", "Retry must keep the selected model");
    check((await page.locator('.conversation-header h1').textContent()) === "厦门市 · 3 天旅行计划", "Final title must match Xiamen destination");
    check((await page.locator('.trip-summary h2').textContent()) === "厦门市", "Summary must match Xiamen");
    check(await page.getByRole("button", { name: "重试原需求" }).count() === 0, "Successful retry must clear the retry button");
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Retry result must not overflow");
    await page.screenshot({ path: `${outDir}/fixture-${width}.png`, fullPage: true });
    results.push({ width, action, target: posted.retry_run_id, session: posted.session_id, destination: "厦门市", posts: 1 });
    await page.unroute("**/api/**");
  }
  check(errors.length === 0, `Browser errors: ${errors.join(", ")}`);
  return { passed: true, results, pageErrors: errors.length, realModelCalls: 0 };
}
