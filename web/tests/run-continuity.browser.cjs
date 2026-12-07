async (page) => {
  const check = (condition, message) => {
    if (!condition) throw new Error(message);
  };
  await page.addInitScript(() => {
    const setTimeoutOriginal = window.setTimeout.bind(window);
    const backoffTimes = new Set([1000, 2000, 4000, 8000, 15000]);
    window.setTimeout = (callback, delay, ...args) =>
      setTimeoutOriginal(callback, backoffTimes.has(delay) ? delay / 40 : delay, ...args);
  });

  const oldPlanId = "older-plan-with-itinerary";
  const planId = "plan-with-itinerary";
  const toolId = "tool-without-itinerary";
  const sessionId = "run-continuity";
  const title = "杭州一日合成方案";
  const oldChange = "旧行程修改了第一天";
  const currentChange = "当前行程修改了第一天";
  let savedTitle = title;
  let planReady = false;
  let posts = 0;
  let polls = 0;
  let streamAttempts = 0;
  let reconnect = false;
  let enrichmentDone = false;
  const patchTargets = [];
  const exportTargets = [];
  const undoTargets = [];

  const itinerary = () => ({
    custom_title: savedTitle,
    answer: "合成杭州行程已就绪",
    request_summary: { destination: "杭州", start_date: "2026-11-01", end_date: "2026-11-01" },
    days: [{ date: "2026-11-01", items: [{ time_slot: "09:00-10:00", title: "西湖步行" }] }],
    transport: [],
    unconfirmed: [],
  });
  const background = () => ({
    status: enrichmentDone ? "done" : "running",
    personas: ["点点"],
    active_persona: "点点",
    label: "正在整理合成攻略",
  });
  const asSse = (event, payload, id) =>
    `${id ? `id: ${id}\n` : ""}event: ${event}\ndata: ${JSON.stringify({ event, ...payload })}\n\n`;

  await page.route("**/api/**", (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const json = (body, status = 200) =>
      route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    const sse = (body) => route.fulfill({ contentType: "text/event-stream", body });
    const active = posts > 1 ? toolId : planId;
    if (path === "/api/health") return json({ registry: {} });
    if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", configured: true, label: "离线合成模型" }] });
    if (path === "/api/sessions") return json({ sessions: posts ? [{ session_id: sessionId, title, latest_run_id: active }] : [] });
    if (path === "/api/runs") {
      if (request.method() === "POST") {
        posts += 1;
        return json({ run_id: posts > 1 ? toolId : planId, session_id: sessionId }, 202);
      }
      return json({ runs: [] });
    }
    if (path === `/api/runs/${planId}/events`) {
      return sse(
        asSse("run_start", { status: "running" }, 1) +
        asSse("run_progress", { status: "running", phase: "tool_call", label: "正在核对合成车次", elapsed_ms: 5000 }) +
        asSse("run_heartbeat", { status: "running", phase: "tool_call", label: "仍在等待合成车次", elapsed_ms: 12000 }),
      );
    }
    if (path === `/api/runs/${planId}`) {
      if (streamAttempts > 0) polls += 1;
      return json({
        run_id: planId,
        session_id: sessionId,
        status: planReady ? "submitted" : "running",
        query: title,
        answer: planReady ? itinerary().answer : "",
        itinerary: planReady ? itinerary() : null,
        ...(planReady && (polls !== 10 || enrichmentDone) ? { background_enrichment: background() } : {}),
        events: [],
      });
    }
    if (path === `/api/runs/${planId}/enrichment/events`) {
      streamAttempts += 1;
      if (streamAttempts === 1 || reconnect) {
        if (reconnect) enrichmentDone = true;
        return sse(asSse("agent_progress", {
          mode: reconnect ? "background_enrichment_done" : "background_enrichment",
          status: reconnect ? "success" : "running",
          label: reconnect ? "后台攻略合成结果已完成" : "已开始后台攻略",
          detail: reconnect ? "后台攻略合成结果已完成" : "",
        }, reconnect ? 4 : 3));
      }
      return route.abort("connectionreset");
    }
    if (path === `/api/runs/${toolId}/events`) return sse(asSse("run_end", { status: "submitted" }, 1));
    if (path === `/api/runs/${toolId}`) return json({
      run_id: toolId, session_id: sessionId, status: "submitted", query: "@气象 杭州天气",
      answer: "合成天气查询完成", itinerary: null, events: [],
    });
    if (path === `/api/sessions/${sessionId}/timeline`) return json({
      session_id: sessionId, title, latest_run_id: toolId, itinerary_run_id: planId,
      latest_status: "submitted", itinerary: itinerary(),
      runs: [
        { run_id: oldPlanId, status: "submitted", query: "较早的杭州行程", has_itinerary: true },
        { run_id: planId, status: "submitted", query: title, has_itinerary: true },
        { run_id: toolId, status: "submitted", query: "@气象 杭州天气", has_itinerary: false },
      ],
      events: [
        { event: "itinerary_diff", run_id: oldPlanId, diff: { headline: oldChange } },
        { event: "itinerary_diff", run_id: planId, diff: { headline: currentChange } },
      ],
      messages: [
        { run_id: oldPlanId, role: "user", content: "较早的杭州行程" },
        { run_id: planId, role: "user", content: title },
        { run_id: toolId, role: "user", content: "@气象 杭州天气" },
        { run_id: toolId, role: "assistant", content: "历史中的合成天气查询" },
      ],
    });
    if (/\/api\/runs\/[^/]+\/itinerary$/.test(path) && request.method() === "PATCH") {
      patchTargets.push(path);
      if (path !== `/api/runs/${planId}/itinerary`) return json({}, 404);
      savedTitle = request.postDataJSON().title;
      return json(itinerary());
    }
    if (path.includes("/export/")) {
      exportTargets.push(path);
      return route.fulfill({ contentType: "text/plain", body: savedTitle });
    }
    if (path.endsWith("/undo") && request.method() === "POST") {
      undoTargets.push(path);
      if (path !== `/api/runs/${planId}/undo`) return json({}, 404);
      return json({ run_id: planId, itinerary: itinerary() });
    }
    return json({});
  });

  await page.goto("http://127.0.0.1:5173");
  const input = page.getByRole("textbox", { name: "输入旅行需求" });
  const send = page.getByRole("button", { name: "发送消息" });
  await input.fill(title);
  await send.click();
  await page.locator(".spotlight-task").getByText("仍在等待合成车次", { exact: true }).waitFor();
  planReady = true;
  await page.getByRole("region", { name: "当前行程摘要" }).waitFor();
  const status = page.locator(".conversation-header .apple-status-pill");
  await status.getByText("后台攻略连接中断，正在同步").waitFor();
  await page.waitForResponse((response) => new URL(response.url()).pathname === `/api/runs/${planId}` && polls >= 22);
  check(await status.getByText("后台攻略连接中断，正在同步").isVisible(), "A long-running job must stay tracked after the polling limit and an incomplete snapshot");
  const attemptsBeforeRestore = streamAttempts;
  reconnect = true;
  await status.getByText("行程已就绪").waitFor();
  check(enrichmentDone && streamAttempts > attemptsBeforeRestore, "The subscription must reopen and receive completion");

  await input.fill("@气象 杭州天气");
  await send.click();
  await page.getByText("合成天气查询完成", { exact: true }).waitFor();
  const summary = page.getByRole("region", { name: "当前行程摘要" });
  const exportMarkdown = async () => {
    const download = summary.getByRole("link", { name: "Markdown", exact: true });
    check(await download.getAttribute("href") === `/api/runs/${planId}/export/markdown`, "Export uses the itinerary run");
    const content = await download.evaluate(async (link) => {
      const response = await fetch(link.href);
      return response.ok ? response.text() : null;
    });
    check(content === savedTitle, "The Markdown link retrieves the current itinerary");
  };
  await exportMarkdown();
  const editTitle = async (value) => {
    await page.getByRole("button", { name: "行内编辑行程标题" }).click();
    const field = page.getByRole("textbox", { name: "行内编辑行程标题" });
    await field.fill(value);
    await field.press("Enter");
    await page.getByText("已更新行程标题", { exact: true }).waitFor();
  };
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  await editTitle("工具查询之后保存的标题");
  const cacheRunIds = await page.evaluate(() =>
    JSON.parse(localStorage.getItem("travel_agent_offline_trips_v1") || "[]").map((trip) => trip.runId)
  );
  check(cacheRunIds.length === 1 && cacheRunIds[0] === planId, "Offline cache is keyed by the itinerary producer");

  await page.reload();
  const historyAnswer = page.getByText("历史中的合成天气查询", { exact: true });
  if (!(await historyAnswer.isVisible())) {
    await page.getByRole("button", { name: "打开历史导航" }).click();
    await page.getByRole("button", { name: /杭州一日合成方案/ }).click();
  }
  await historyAnswer.waitFor();
  await exportMarkdown();
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  await editTitle("打开历史之后保存的标题");
  check(patchTargets.length === 2 && patchTargets.every((path) => path === `/api/runs/${planId}/itinerary`), "Both edits target the original itinerary");
  check(exportTargets.length === 2 && exportTargets.every((path) => path === `/api/runs/${planId}/export/markdown`), "Both downloads target the original itinerary");

  await page.getByRole("button", { name: "关闭行程详情", exact: true }).click();
  const changeCards = page.getByRole("region", { name: "校验器改动摘要" });
  const oldCard = changeCards.filter({ hasText: oldChange });
  await oldCard.waitFor();
  check(await oldCard.getByRole("button", { name: "撤销此改" }).count() === 0, "Older rounds must not offer undo");
  await changeCards.filter({ hasText: currentChange }).getByRole("button", { name: "撤销此改" }).click();
  await page.getByText("已撤销最近一次修改", { exact: true }).waitFor();
  check(undoTargets.length === 1 && undoTargets[0] === `/api/runs/${planId}/undo`, "Undo targets the displayed itinerary");
  return { passed: true };
}
