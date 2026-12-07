async (page) => {
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const errors = [];
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/run-timeout-20261012/").replace(/[\\/]+$/, "");
  let posts = 0;
  page.on("pageerror", (error) => errors.push(error.message));
  const record = {
    run_id: "timeout-fixture", session_id: "timeout-session", status: "timeout",
    query: "出发地：广东省 / 深圳市\n\n黄山三天（合成 UI 测试）", answer: "", itinerary: null,
    messages: [{ role: "user", content: "出发地：广东省 / 深圳市\n\n黄山三天（合成 UI 测试），日期与人数待确认。" }],
    events: [
      { event: "tool_result", name: "rednote__search_notes", ok: true },
      { event: "tool_result", name: "local__submit_answer", ok: false, error_code: "COVERAGE_INCOMPLETE" },
      { event: "run_end", status: "timeout", total_tokens: 100, ts: "2026-10-12T12:53:14Z" },
    ],
    ended_at: "2026-10-12T12:53:14Z", model_profile: "openai-gpt",
  };
  await page.route("**/api/**", (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST") posts += 1;
    const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/api/models") return json({ default_profile: "openai-gpt", models: [{ id: "openai-gpt", label: "离线测试模型", model: "fixture", configured: true }] });
    if (path === "/api/sessions") return json({ sessions: [{ session_id: record.session_id, title: record.query, latest_run_id: record.run_id }] });
    if (path === "/api/runs") return json({ runs: [record] });
    if (path === `/api/runs/${record.run_id}`) return json(record);
    return json({ error: "fixture has no itinerary or external image" }, 404);
  });
  for (const [width, height] of [[1440, 960], [1280, 800]]) {
    await page.setViewportSize({ width, height });
    await page.goto("http://127.0.0.1:5173");
    if (!(await page.locator(".sidebar").isVisible())) await page.getByRole("button", { name: "打开历史导航" }).click();
    await page.getByRole("button", { name: /黄山三天（合成 UI 测试）/ }).click();
    await page.getByText(/中断原因：运行超时/).waitFor();
    check(await page.getByText("已完成步骤：搜索攻略。").count() === 1, "Recovery copy must identify the completed search operation");
    check(await page.getByText("未完成步骤：提交行程。").count() === 1, "Failure copy must identify the failed submission operation");
    check(!(await page.locator("body").innerText()).includes("rednote__search_notes"), "User-facing status must not expose internal tool identifiers");
    check(await page.locator('.status-timeout').count() === 1, "Timeout must have its own badge");
    check(await page.locator('.status-timeout').textContent() === "已超时", "Timeout must not say completed");
    check(await page.locator('.status-submitted').count() === 0, "Timeout must not retain a completed badge");
    check(await page.locator('.trip-summary').count() === 0, "No itinerary must not show a stale trip summary");
    await page.getByRole("region", { name: "执行进度", exact: true }).waitFor();
    check(await page.locator('.timeline-event.event-error').filter({ hasText: "运行结束" }).count() === 1, "Timeout terminal event must have an error state");
    await page.evaluate(async () => { await document.fonts.ready; await Promise.all(Array.from(document.images, (img) => img.decode().catch(() => {}))); });
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Timeout layout must not overflow horizontally");
    check(await page.locator(".user-copy").first().textContent() === "黄山三天（合成 UI 测试），日期与人数待确认。", "The automatic origin stays out of restored chat messages");
    await page.screenshot({ path: `${outDir}/timeout-${width}.png`, fullPage: true });
  }
  record.status = "failed";
  record.error = "模型服务拒绝本次请求（HTTP 400），请核对模型名称与接口配置";
  record.events = [
    { event: "run_start", model: "qwen3.5:4b-64k" },
    { event: "llm_request", step: 3 },
    { event: "llm_attempt", phase: "local_soft_timeout", model: "qwen3.5:4b-64k", elapsed_ms: 240000, status: "timeout" },
    { event: "model_fallback", model: "deepseek-chat", status: "warning" },
    { event: "run_end", status: "failed" },
  ];
  await page.goto("http://127.0.0.1:5173");
  if (!(await page.locator(".sidebar").isVisible())) await page.getByRole("button", { name: "打开历史导航" }).click();
  await page.getByRole("button", { name: /黄山三天（合成 UI 测试）/ }).click();
  await page.getByText(/第 3 步，.*达到等待上限（240 秒），已切换到 deepseek-chat/).waitFor();
  await page.getByText(/deepseek-chat 接手后，模型服务拒绝了请求（HTTP 400）/).waitFor();
  check(posts === 0, "History verification must not start a model run");
  check(errors.length === 0, "Browser must have no page errors");
  await page.unroute("**/api/**");
  return { passed: true, widths: [1440, 1280], modelCalls: 0, pageErrors: errors.length, checks: "timeout badge, history restore, failure explanation, inspectable terminal event, no stale summary, no overflow" };
}
