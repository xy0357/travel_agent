async (page) => {
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const pageErrors = [];
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/run-completion-20261012/").replace(/[\\/]+$/, "");
  const results = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));
  const itinerary = {
    request_summary: { destination: "杭州（离线测试）", start_date: null, end_date: null, travelers: null, budget_cny: null },
    answer: "合成最终答案：结果已经自动同步，日期与人数待确认。",
    transport: [],
    days: [{ date: "第1天", items: [{ time_slot: "09:00-10:00", title: "合成景点步行", tips: "合成 UI 夹具", source: { kind: "inference", note: "合成 UI 夹具" } }] }],
    budget_estimate: { breakdown: [], total_cny: null },
    unconfirmed: ["实际日期和人数待确认（离线测试）"],
  };
  for (const [mode, width, height] of [
    ["delayed", 1440, 960], ["missing-end", 1440, 960],
    ["read-failure", 1440, 960], ["silent", 1280, 800], ["cancel", 1440, 960],
    ["cancel-failure", 1440, 960], ["cancel-pending", 1440, 960],
  ]) {
    let posts = 0;
    let reads = 0;
    let itineraryReads = 0;
    let streamRequests = 0;
    let cancelled = false;
    const heldStreams = [];
    const record = {
      run_id: `completion-${mode}`, session_id: `session-${mode}`, status: "submitted",
      query: "杭州一日（合成 UI 测试）", answer: itinerary.answer, itinerary,
      model_profile: "openai-gpt", events: [
        { event: "run_start", ts: "2026-10-12T12:00:00Z" },
        { event: "output_validated", schema_ok: true, ts: "2026-10-12T12:00:01Z",
          ...(mode === "delayed" ? { evidence_status: "passed", experience_status: "needs_revision", experience_issues: ["第2天没有游览"] } : {}) },
        { event: "run_end", status: "submitted", ts: "2026-10-12T12:00:02Z" },
      ],
    };
    await page.route("**/api/**", async (route) => {
      const request = route.request();
      const path = new URL(request.url()).pathname;
      const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
      if (path === "/api/models") return json({ default_profile: "openai-gpt", models: [{ id: "openai-gpt", label: "离线测试模型", model: "fixture", configured: true }] });
      if (path === "/api/sessions") return json({ sessions: [] });
      if (path === "/api/runs") {
        if (request.method() === "POST") { posts += 1; return json({ run_id: record.run_id, session_id: record.session_id }, 202); }
        return json({ runs: posts && !cancelled ? [record] : [] });
      }
      if (path.endsWith("/cancel")) {
        if (mode === "cancel-failure") return json({ error: "Temporary fixture failure" }, 503);
        cancelled = true;
        return json({ ...record, status: mode === "cancel-pending" ? "cancelling" : "cancelled", answer: "", itinerary: null });
      }
      if (path.endsWith("/itinerary")) { itineraryReads += 1; return json(itinerary); }
      if (path.endsWith("/events")) {
        streamRequests += 1;
        if (["silent", "cancel", "cancel-failure", "cancel-pending"].includes(mode)) { heldStreams.push(route); return; }
        const names = mode === "missing-end" ? record.events.slice(0, 1) : [record.events[0], record.events[2]];
        const body = names.map((event) => `event: ${event.event}\ndata: ${JSON.stringify(event)}\n\n`).join("");
        return route.fulfill({ contentType: "text/event-stream", body });
      }
      if (path === `/api/runs/${record.run_id}`) {
        reads += 1;
        if (cancelled) return json({ ...record, status: mode === "cancel-pending" && reads === 1 ? "cancelling" : "cancelled", answer: "", itinerary: null });
        if (mode === "cancel-failure" && reads === 1) return json({ ...record, status: "running", answer: "", itinerary: null });
        if (mode === "read-failure" && reads === 1) return json({ error: "Temporary fixture failure" }, 503);
        if (mode === "delayed" && reads === 1) return json({ ...record, status: "running", answer: "", itinerary: null });
        return json(mode === "delayed" ? { ...record, itinerary: null } : record);
      }
      return json({ error: "No external requests in offline fixture" }, 404);
    });
    await page.setViewportSize({ width, height });
    await page.goto("http://127.0.0.1:5173");
    await page.getByRole("textbox", { name: "输入旅行需求" }).fill(record.query);
    await page.waitForFunction(() => !document.querySelector('.send-button')?.disabled);
    const documentId = await page.evaluate(() => { window.completionDocumentId = Math.random(); return window.completionDocumentId; });
    await page.getByRole("button", { name: "发送消息" }).click();
    if (mode === "cancel") {
      await page.getByRole("button", { name: "停止规划" }).click();
      await page.locator(".apple-status-pill").click();
      await page.getByRole("dialog", { name: "运行状态与更多操作" }).getByRole("button", { name: /开启新旅程/ }).click();
      await page.waitForTimeout(5_300);
      check(await page.locator('.message-assistant .answer-copy').count() === 0, "Cancelled result must not reappear in a new session");
      check(reads <= 1, "A new session must clear cancellation reconciliation and polling");
    } else if (mode === "cancel-failure") {
      await page.getByRole("button", { name: "停止规划" }).click();
      await page.getByText("未能确认停止，仍在同步运行状态。请检查后端连接后再次点击“停止规划”。", { exact: true }).waitFor();
      check(await page.getByRole("button", { name: "停止规划" }).count() === 1, "A rejected cancellation must keep tracking controls");
      check(await page.locator('.conversation-header .status-cancelled').count() === 0, "A rejected cancellation must never claim it stopped");
      await page.locator('.message-assistant .answer-copy').filter({ hasText: "合成最终答案" }).waitFor({ timeout: 15_000 });
      check(reads >= 2, "A rejected cancellation must keep polling the final result");
    } else if (mode === "cancel-pending") {
      await page.getByRole("button", { name: "停止规划" }).click();
      await page.waitForFunction(() => document.body.textContent.includes("正在等待服务端确认停止"));
      check(await page.getByRole("button", { name: "停止规划" }).count() === 1, "Cancelling is still pending until server confirmation");
      check(await page.locator('.conversation-header .status-cancelled').count() === 0, "Pending cancellation must not claim it stopped");
      await page.locator('.conversation-header .status-cancelled').waitFor({ timeout: 10_000 });
      check(reads >= 2, "Cancellation must reconcile the final server status");
    } else {
      await page.locator('.message-assistant .answer-copy').filter({ hasText: "合成最终答案" }).waitFor({ timeout: 15_000 });
      check(await page.locator('.message-assistant .answer-copy').count() === 1, "Final answer must appear exactly once");
      check(await page.locator('.conversation-header .status-submitted').textContent() === (mode === "delayed" ? "行程草稿 · 安排待完善" : "行程已生成 · 资料待补全"), "Status must preserve incomplete experience and unconfirmed facts");
      await page.locator(".apple-status-pill").click();
      const statusPopover = page.getByRole("dialog", { name: "运行状态与更多操作" });
      const assessmentText = await statusPopover.locator(".apple-popover-meta").textContent();
      check(assessmentText.includes(mode === "delayed" ? "校验通过" : "尚未评估"), "Evidence has its own result, legacy traces stay unassessed");
      if (mode === "delayed") check(assessmentText.includes("需完善安排"), "Passing evidence must not hide incomplete experience");
      await page.keyboard.press("Escape");
      check(await page.getByRole("region", { name: "当前行程摘要" }).count() === 1, "Summary must update automatically");
      check(await page.getByRole("button", { name: "停止规划" }).count() === 0, "Sending controls must be restored");
      await page.getByRole("region", { name: "执行进度", exact: true }).waitFor();
      check(await page.locator('.timeline-event').count() === 3, "Final record must restore all execution events");
      check(await page.locator(".user-copy").first().evaluate(bubble => {
        const box = bubble.getBoundingClientRect();
        const row = bubble.closest(".message-user").getBoundingClientRect();
        return box.width < row.width * .75 && Math.abs(box.right - row.right) < 2;
      }), "Short user messages are compact and align with the right edge");
      if (mode === "delayed" || mode === "silent") await page.screenshot({ path: `${outDir}/quality-${mode}-${width}.png`, fullPage: true });
      await page.getByRole("button", { name: "查看行程详情" }).click();
      await page.getByRole("tab", { name: "逐日" }).click();
      await page.getByText("合成景点步行", { exact: true }).waitFor();
      check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Completed layout must not overflow");
      if (mode === "delayed" || mode === "silent") await page.screenshot({ path: `${outDir}/${mode}-${width}.png`, fullPage: true });
      if (mode === "delayed") check(itineraryReads === 1, "Missing inline itinerary must load from the artifact endpoint");
      const completedReads = reads;
      await page.waitForTimeout(5_300);
      check(reads === completedReads, "Completion must stop polling");
    }
    check(await page.evaluate(() => window.completionDocumentId) === documentId, "Result must arrive without reloading the document");
    check(posts === 1, "Recovery must never resubmit the model run");
    for (const route of heldStreams) await route.abort().catch(() => {});
    results.push({ mode, width, posts, reads, itineraryReads, streamRequests, noReload: true });
    await page.unroute("**/api/**");
  }
  let historyHidden = false;
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const json = (body) => route.fulfill({ contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/api/models") return json({ default_profile: "openai-gpt", models: [{ id: "openai-gpt", label: "离线测试模型", model: "fixture", configured: true }] });
    if (path === "/api/sessions") return json({ sessions: historyHidden ? [] : [{ session_id: "privacy-session", title: "隐私文案离线夹具", latest_run_id: "privacy-run", latest_status: "finished" }] });
    if (path === "/api/runs") return json({ runs: [] });
    if (path === "/api/sessions/clear") { historyHidden = true; return json({ cleared_count: 1, ["undo_token"]: "undo-fixture", protected_session_ids: [] }); }
    if (path === "/api/sessions/restore") { historyHidden = false; return json({ restored_count: 1 }); }
    return json({ error: "No external requests in offline fixture" });
  });
  await page.goto("http://127.0.0.1:5173");
  await page.getByRole("button", { name: "打开历史导航" }).click();
  await page.getByRole("button", { name: /清理最近对话|隐藏最近对话/ }).click();
  const confirmation = page.locator(".history-clear-confirm");
  check((await confirmation.textContent()).includes("记忆仍保留"), "History confirmation must disclose retained memory");
  check((await confirmation.textContent()).includes("仅隐藏"), "History confirmation must describe reversible hiding");
  await confirmation.getByRole("button", { name: "确认隐藏" }).click();
  await page.getByRole("status").filter({ hasText: "已隐藏 1 条最近对话，可撤销；源文件和记忆仍保留。" }).waitFor();
  await page.getByRole("button", { name: "撤销隐藏" }).click();
  await page.getByRole("status").filter({ hasText: "已恢复 1 条最近对话" }).waitFor();
  check(!historyHidden, "Undo restores only history visibility");
  await page.unroute("**/api/**");
  check(pageErrors.length === 0, `Unexpected browser errors: ${pageErrors.join(", ")}`);
  return { passed: true, results, pageErrors: pageErrors.length, realModelCalls: 0 };
}
