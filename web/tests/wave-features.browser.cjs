async (page) => {
  const check = (ok, message) => {
    if (!ok) throw new Error(message);
  };
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));

  const itineraryV1 = {
    answer: "东京2天初版行程，含浅草寺与上野恩赐公园，参考总花费 ¥9000。",
    request_summary: {
      origin: "上海",
      destination: "东京",
      start_date: "2026-11-25",
      end_date: "2026-11-26",
      travelers: 2,
      budget_cny: 12000,
    },
    transport: [
      {
        mode: "flight",
        from_name: "上海浦东",
        to_name: "东京成田",
        duration_min: 180,
        fare_cny: 4200,
        departure_window: "09:00-13:00",
        summary: "往返国际航班参考",
        source: { kind: "inference" },
      },
    ],
    days: [
      {
        date: "2026-11-25",
        weather: { text: "中雨", temp_min: 12, temp_max: 18, source: { kind: "tool" } },
        items: [
          { title: "浅草寺", time_slot: "14:00-16:00", duration_min: 120, source: { kind: "tool" } },
          { title: "晴空塔展望台", time_slot: "16:30-18:30", duration_min: 120, source: { kind: "tool" } },
        ],
      },
      {
        date: "2026-11-26",
        weather: { text: "晴", temp_min: 13, temp_max: 20, source: { kind: "tool" } },
        items: [
          { title: "上野恩赐公园", time_slot: "09:30-12:00", duration_min: 150, source: { kind: "tool" } },
        ],
      },
    ],
    budget_estimate: {
      total_cny: 9000,
      breakdown: [
        { item: "往返机票与市内交通", amount_cny: 4600 },
        { item: "东京酒店住宿与餐饮", amount_cny: 4400 },
      ],
    },
    unconfirmed: [],
  };

  const itineraryV2 = {
    ...itineraryV1,
    answer: "已将第 2 天改为东京国立博物馆室内游览，参考总花费 ¥9400。",
    days: [
      itineraryV1.days[0],
      {
        date: "2026-11-26",
        weather: { text: "晴", temp_min: 13, temp_max: 20, source: { kind: "tool" } },
        items: [
          { title: "东京国立博物馆", time_slot: "09:30-12:00", duration_min: 150, source: { kind: "tool" } },
        ],
      },
    ],
    budget_estimate: {
      total_cny: 9400,
      breakdown: [
        { item: "往返机票与市内交通", amount_cny: 4600 },
        { item: "东京酒店住宿与门票餐饮", amount_cny: 4800 },
      ],
    },
  };

  const eventsV2 = [
    { event: "run_start", run_id: "wave-run-2", ts: "2026-11-22T09:00:00Z" },
    {
      event: "tool_result",
      run_id: "wave-run-2",
      call_id: "rn_wave9_1",
      name: "rednote__search_notes",
      ok: true,
      tool_card: {
        card_type: "rednote",
        persona: "小红书",
        headline: "找到 2 篇「东京 2日游 旅游攻略」笔记",
        total_count: 2,
        replyable: true,
        items: [
          {
            id: "rn-1",
            title: "浅草寺清晨错峰路线",
            subtitle: "早上8点前先拍雷门再逛仲见世商店街",
            detail: "早上8点前人最少，拍完雷门沿仲见世步行前往隅田公园顺路看晴空塔。",
            meta: "@漫游君 · 赞 240",
          },
          {
            id: "rn-2",
            title: "谷中银座下町美食散策",
            subtitle: "可乐饼与咖啡老店串联，步行约2公里不折返",
            detail: "从日暮里站西口出发，夕阳阶梯拍照后吃手工可乐饼与昭和风咖啡店。",
            meta: "@甜筒 · 赞 180",
          },
        ],
      },
      ts: "2026-11-22T09:00:01Z",
    },
    {
      event: "itinerary_diff",
      run_id: "wave-run-2",
      diff: {
        headline: "已将第 2 天上野恩赐公园调整为东京国立博物馆",
        items: [{ section: "day_2", label: "第 2 天", detail: "上野恩赐公园 → 东京国立博物馆" }],
        budget_before: 9000,
        budget_after: 9400,
        changed_sections: ["day_2", "budget"],
      },
      ts: "2026-11-22T09:00:02Z",
    },
    { event: "run_end", run_id: "wave-run-2", status: "submitted", ts: "2026-11-22T09:00:03Z" },
  ];

  let currentItinerary = itineraryV2;
  let undoCalled = 0;
  let fxRefreshCalled = 0;
  let workspaceDoc = { tasks: [], notes: "", expenses: [], companions: [], wishlist: [] };
  let workspaceRevision = 1;
  let workspacePutCount = 0;
  let patchCalls = [];
  const createdRunPayloads = [];
  let waveRunSeq = 2;
  let memories = [
    {
      memory_id: "mem-1",
      category: "preference",
      content: "偏好靠窗座位",
      source: "manual",
      created_at: "2026-11-22T08:00:00Z",
    },
  ];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    const json = (body, status = 200) =>
      route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });

    if (path === "/api/models") {
      return json({
        default_profile: "deepseek-chat",
        models: [{ id: "deepseek-chat", label: "DeepSeek Chat", model: "deepseek-chat", configured: true }],
      });
    }
    if (path === "/api/capabilities") {
      return json({ modules: [], checked_at: "2026-11-22T09:00:00Z" });
    }
    if (path === "/api/memories" && request.method() === "GET") {
      return json({ memories });
    }
    if (path === "/api/memories" && request.method() === "POST") {
      const body = request.postDataJSON();
      const created = {
        memory_id: `mem-${memories.length + 1}`,
        category: body.category || "preference",
        content: body.content,
        source: "manual",
        created_at: "2026-11-22T09:05:00Z",
      };
      memories = [created, ...memories];
      return json(created, 201);
    }
    if (path === "/api/usage/summary") {
      return json({
        total_runs: 2,
        runs_with_usage: 2,
        total_prompt_tokens: 4500,
        total_completion_tokens: 1800,
        total_cached_tokens: 1200,
        total_tokens: 6300,
        cache_hit_rate: 0.2667,
        estimated_cost_cny: 0.012,
        pricing_note: "费用按 config/models.yaml 静态单价估算，仅供参考。",
        by_model: [
          {
            model: "deepseek-chat",
            runs: 2,
            prompt_tokens: 4500,
            completion_tokens: 1800,
            cached_tokens: 1200,
            total_tokens: 6300,
            estimated_cost_cny: 0.012,
            is_free_or_local: false,
          },
        ],
        recent_runs: [
          {
            run_id: "wave-run-2",
            query: "东京2日游调整博物馆",
            destination_hint: "东京",
            created_at: "2026-11-22T09:00:00Z",
            status: "submitted",
            model: "deepseek-chat",
            prompt_tokens: 2500,
            completion_tokens: 900,
            cached_tokens: 600,
            total_tokens: 3400,
            estimated_cost_cny: 0.0068,
          },
        ],
      });
    }
    if (path === "/api/fx/rates") {
      if (url.searchParams.get("refresh") === "1") fxRefreshCalled += 1;
      return json({
        base: "CNY",
        source: "live_reference",
        updated_at: "2026-11-22T09:00:00Z",
        disclaimer: "参考汇率仅作预算换算。",
        rates: {
          JPY: { unit_base: 100, cny_per_base: 4.8, source: "live_reference", updated_at: "2026-11-22T09:00:00Z" },
          USD: { unit_base: 1, cny_per_base: 7.2, source: "static_fallback", updated_at: null },
        },
      });
    }
    if (path === "/api/sessions") {
      return json({
        sessions: [
          {
            session_id: "wave-session",
            title: "上海去东京2天",
            destination: "东京",
            days: 2,
            run_count: 2,
            latest_run_id: "wave-run-2",
            latest_status: "submitted",
            updated_at: "2026-11-22T09:00:03Z",
          },
        ],
      });
    }
    if (path === "/api/sessions/wave-session/timeline") {
      return json({
        session_id: "wave-session",
        title: "上海去东京2天",
        run_count: 2,
        latest_run_id: "wave-run-2",
        latest_status: "submitted",
        destination_hint: "东京",
        destination_images: [],
        itinerary: currentItinerary,
        runs: [
          {
            run_id: "wave-run-1",
            status: "submitted",
            query: "上海去东京玩2天",
            answer: itineraryV1.answer,
            created_at: "2026-11-22T08:55:00Z",
            ended_at: "2026-11-22T08:55:10Z",
            has_itinerary: true,
          },
          {
            run_id: "wave-run-2",
            status: "submitted",
            query: "第2天换成东京国立博物馆",
            answer: currentItinerary.answer,
            created_at: "2026-11-22T09:00:00Z",
            ended_at: "2026-11-22T09:00:03Z",
            has_itinerary: true,
          },
        ],
        messages: [
          { id: "m1", role: "user", content: "上海去东京玩2天", created_at: "2026-11-22T08:55:00Z", run_id: "wave-run-1" },
          { id: "m2", role: "assistant", content: itineraryV1.answer, created_at: "2026-11-22T08:55:10Z", run_id: "wave-run-1" },
          { id: "m3", role: "user", content: "第2天换成东京国立博物馆", created_at: "2026-11-22T09:00:00Z", run_id: "wave-run-2" },
          { id: "m4", role: "assistant", content: currentItinerary.answer, created_at: "2026-11-22T09:00:03Z", run_id: "wave-run-2" },
        ],
        events: eventsV2,
      });
    }
    if (path === "/api/runs" && request.method() === "GET") {
      return json({
        runs: [
          {
            run_id: "wave-run-2",
            session_id: "wave-session",
            status: "submitted",
            query: "第2天换成东京国立博物馆",
            destination_hint: "东京",
            answer: currentItinerary.answer,
            itinerary: currentItinerary,
            issues: [],
            replay: false,
            created_at: "2026-11-22T09:00:00Z",
          },
          {
            run_id: "wave-run-1",
            session_id: "wave-session",
            status: "submitted",
            query: "上海去东京玩2天",
            destination_hint: "东京",
            answer: itineraryV1.answer,
            itinerary: itineraryV1,
            issues: [],
            replay: false,
            created_at: "2026-11-22T08:55:00Z",
          },
        ],
      });
    }
    if (path === "/api/runs/wave-run-1" || path === "/api/runs/wave-run-1/itinerary") {
      return json(path.endsWith("/itinerary") ? itineraryV1 : {
        run_id: "wave-run-1",
        session_id: "wave-session",
        status: "submitted",
        query: "上海去东京玩2天",
        answer: itineraryV1.answer,
        itinerary: itineraryV1,
        issues: [],
        replay: false,
      });
    }
    if (path === "/api/runs/wave-run-2" || path === "/api/runs/wave-run-2/itinerary") {
      if (path.endsWith("/itinerary") && request.method() === "PATCH") {
        const body = request.postDataJSON();
        patchCalls.push(body);
        if (body.title === "触发回滚的标题") {
          return json({ error: { code: "PATCH_FAILED", message: "模拟标题保存失败" } }, 500);
        }
        if (typeof body.title === "string") {
          currentItinerary = { ...currentItinerary, custom_title: body.title };
        }
        if (Array.isArray(body.item_updates)) {
          const nextDays = currentItinerary.days.map((d, di) => ({
            ...d,
            items: d.items.map((it, ii) => {
              const hit = body.item_updates.find((u) => u.day_index === di && u.item_index === ii);
              return hit ? { ...it, tips: hit.tips } : it;
            }),
          }));
          currentItinerary = { ...currentItinerary, days: nextDays };
        }
        return json(currentItinerary);
      }
      return json(path.endsWith("/itinerary") ? currentItinerary : {
        run_id: "wave-run-2",
        session_id: "wave-session",
        status: "submitted",
        query: "第2天换成东京国立博物馆",
        answer: currentItinerary.answer,
        itinerary: currentItinerary,
        issues: [],
        replay: false,
        events: eventsV2,
      });
    }
    if (path === "/api/runs/wave-run-2/undo" && request.method() === "POST") {
      undoCalled += 1;
      currentItinerary = itineraryV1;
      return json({
        run_id: "wave-run-2",
        session_id: "wave-session",
        itinerary: itineraryV1,
        diff: {
          headline: "已撤销本次改动，恢复为上一版行程",
          items: [{ section: "day_2", label: "第 2 天", detail: "已恢复上野恩赐公园" }],
          changed_sections: ["day_2"],
        },
      });
    }
    if (path === "/api/runs/wave-run-2/workspace" || /^\/api\/runs\/wave-run-\d+\/workspace$/.test(path)) {
      if (request.method() === "PUT") {
        workspacePutCount += 1;
        const body = request.postDataJSON();
        workspaceDoc = body.document;
        workspaceRevision += 1;
        return json({ revision: workspaceRevision, updated_at: "2026-11-22T09:10:00Z", document: workspaceDoc });
      }
      return json({ revision: workspaceRevision, updated_at: "2026-11-22T09:00:00Z", document: workspaceDoc });
    }
    if (path === "/api/runs" && request.method() === "POST") {
      const body = request.postDataJSON();
      createdRunPayloads.push(body);
      waveRunSeq += 1;
      const runId = `wave-run-${waveRunSeq}`;
      return json({ run_id: runId, session_id: "wave-session", status: "queued" }, 202);
    }
    if (/^\/api\/runs\/wave-run-\d+\/events$/.test(path)) {
      const runId = path.split("/")[3];
      return route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: `event: run_end\ndata: {"event":"run_end","run_id":"${runId}","status":"submitted"}\n\n`,
      });
    }
    if (/^\/api\/runs\/wave-run-(?:[3-9]|\d{2,})(?:\/itinerary)?$/.test(path)) {
      const runId = path.split("/")[3];
      const lastPayload = createdRunPayloads[createdRunPayloads.length - 1] || {};
      return json(path.endsWith("/itinerary") ? currentItinerary : {
        run_id: runId,
        session_id: "wave-session",
        status: "submitted",
        query: lastPayload.query || "",
        answer: `已按候选池/拖拽操作完成第${createdRunPayloads.length}次局部调整。`,
        itinerary: currentItinerary,
        issues: [],
        replay: false,
        events: [{ event: "run_end", run_id: runId, status: "submitted", ts: "2026-11-22T09:12:00Z" }],
      });
    }
    return json({});
  });

  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("http://127.0.0.1:5173", { waitUntil: "networkidle" });

  // Open history and select Tokyo session.
  await page.getByRole("button", { name: "打开历史导航" }).click();
  await page.locator(".session-item").first().click();

  // Apple HIG Editorial Paper + Cobalt Tactile conversation view: left sidebar collapsed by default, #f5f5f7 canvas (no WebGL), #2458d3 cobalt user bubble, glass header, right rail.
  check(!(await page.locator(".sidebar").isVisible()), "Left sidebar must be collapsed by default in conversation view");
  await page.getByRole("region", { name: "群聊消息框" }).waitFor();
  check(
    (await page.locator("canvas.conversation-webgl-canvas").count()) === 0,
    "Conversation view must not mount WebGL stage canvas",
  );
  const canvasStyle = await page.locator("main.conversation").evaluate((el) => {
    const s = getComputedStyle(el);
    return { bgImage: s.backgroundImage || "none", bgColor: s.backgroundColor || "" };
  });
  check(
    canvasStyle.bgImage === "none" && canvasStyle.bgColor === "rgb(245, 245, 247)",
    `Conversation stage must use Editorial Paper #f5f5f7, got: ${JSON.stringify(canvasStyle)}`,
  );
  await page.locator(".message-user-lane .user-avatar svg.wx-avatar-svg").first().waitFor();
  const avatarMetrics = await page.evaluate(() => {
    const collect = (selector) =>
      Array.from(document.querySelectorAll(selector)).map((el) => {
        const rect = el.getBoundingClientRect();
        const svg = el.querySelector("svg.wx-avatar-svg");
        const svgRect = svg ? svg.getBoundingClientRect() : null;
        return {
          persona: el.getAttribute("data-avatar-persona") || "",
          w: rect.width,
          h: rect.height,
          svgW: svgRect?.width || 0,
          svgH: svgRect?.height || 0,
        };
      });
    return {
      users: collect(".message-user-lane .user-avatar"),
      assistants: collect(".assistant-avatar"),
      bots: collect(".group-chat-feed .group-bot-avatar"),
    };
  });
  check(
    avatarMetrics.users.length >= 1 &&
      avatarMetrics.users.every((a) => a.persona === "我" && a.w >= 34 && a.svgW >= 32 && a.svgH >= 32) &&
      avatarMetrics.assistants.length >= 1 &&
      avatarMetrics.assistants.every((a) => a.w >= 34 && a.svgW >= 32 && a.svgH >= 32) &&
      avatarMetrics.bots.length >= 1 &&
      avatarMetrics.bots.every((a) => a.w >= 34 && a.svgW >= 32 && a.svgH >= 32),
    `Every group chat participant must render an illustrated portrait avatar, got: ${JSON.stringify(avatarMetrics)}`,
  );
  const bubbleMetrics = await page.locator(".user-copy").first().evaluate((el) => {
    const s = getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    return {
      bgColor: s.backgroundColor || "",
      bgImage: s.backgroundImage || "none",
      color: s.color || "",
      width: rect.width,
      radius: parseFloat(s.borderTopLeftRadius || "0"),
    };
  });
  check(
    bubbleMetrics.width <= 520 &&
      bubbleMetrics.bgImage.includes("36, 88, 211") &&
      bubbleMetrics.color === "rgb(255, 255, 255)" &&
      bubbleMetrics.radius >= 16,
    `User bubble should use cobalt tactile blue styling, got: ${JSON.stringify(bubbleMetrics)}`,
  );
  const headerMetrics = await page.locator(".conversation-header").evaluate((el) => {
    const s = getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    return {
      height: rect.height,
      backdrop: s.backdropFilter || s.webkitBackdropFilter || "none",
      radius: parseFloat(s.borderTopLeftRadius || "0"),
    };
  });
  check(
    headerMetrics.height <= 64 &&
      headerMetrics.radius === 0 &&
      headerMetrics.backdrop !== "none",
    `Conversation header should be a compact glass title bar, got: ${JSON.stringify(headerMetrics)}`,
  );
  const dock = page.locator('aside[aria-label="当前行程实时看板"]');
  const dockStyle = await dock.evaluate((el) => {
    const s = getComputedStyle(el);
    return {
      bgImage: s.backgroundImage || "none",
      shadow: s.boxShadow || "none",
      backdrop: s.backdropFilter || s.webkitBackdropFilter || "none",
      radius: parseFloat(s.borderTopLeftRadius || "0"),
    };
  });
  check(
    dockStyle.radius === 0 &&
      dockStyle.backdrop === "none" &&
      dockStyle.shadow === "none" &&
      dockStyle.bgImage === "none",
    `Right dock should stay flush without shadow or gradient, got: ${JSON.stringify(dockStyle)}`,
  );
  const composerBox = await page.locator(".composer").boundingBox();
  check(composerBox && composerBox.height < 220, `Conversation composer should stay compact, got height=${composerBox?.height}`);
  await page.getByRole("button", { name: "打开历史导航", exact: true }).click();
  await page.locator(".sidebar.is-open").waitFor();
  await page.getByRole("button", { name: "关闭历史导航", exact: true }).click();

  await dock.getByRole("tab", { name: /谁在工作/ }).click();
  await dock.locator(".bot-roster-row .group-bot-avatar svg.wx-avatar-svg").first().waitFor();
  const rosterAvatars = await dock.locator(".bot-roster-row .group-bot-avatar").evaluateAll((els) =>
    els.map((el) => {
      const r = el.getBoundingClientRect();
      const s = el.querySelector("svg.wx-avatar-svg")?.getBoundingClientRect();
      return { w: r.width, svgW: s?.width || 0, persona: el.getAttribute("data-avatar-persona") || "" };
    }),
  );
  check(
    rosterAvatars.length >= 6 && rosterAvatars.every((a) => a.w === 32 && a.svgW >= 30 && Boolean(a.persona)),
    `Every roster member must render a 32px portrait avatar, got: ${JSON.stringify(rosterAvatars)}`,
  );
  await dock.getByRole("tab", { name: /当前行程/ }).click();

  await dock.getByText("东京 · 2 天").waitFor();
  await dock.getByRole("button", { name: "分享与导出" }).click();
  const exportPopover = page.getByRole("dialog", { name: "分享与导出行程" });
  await exportPopover.locator('a[href*="/export/html"]').waitFor();
  // Clicking 生成微信长图 must close the SmartPopover and open ShareCardDialog above overlays.
  await exportPopover.getByRole("button", { name: "生成微信长图" }).click();
  await exportPopover.waitFor({ state: "detached" });
  const shareDialog = page.getByRole("dialog", { name: "微信群分享长图" });
  await shareDialog.waitFor();
  const shareZ = await page.locator(".share-modal-backdrop").evaluate((el) => Number(getComputedStyle(el).zIndex));
  check(shareZ > 125, `Share modal z-index must exceed context menu (125), got ${shareZ}`);
  await page.keyboard.press("Escape");
  await shareDialog.waitFor({ state: "detached" });
  check(await dock.isVisible(), "Escape on ShareCardDialog must not close dock or inspector");
  await dock.getByRole("tab", { name: "日程" }).click();
  await dock.getByRole("button", { name: "顺路重排" }).first().waitFor();
  await dock.getByRole("button", { name: "雨天 Plan B" }).first().waitFor();

  // Wave 1: Diff undo button restores previous itinerary.
  const undoBtn = page.getByRole("button", { name: "撤销此改" });
  await undoBtn.waitFor();
  await undoBtn.click();
  check(undoCalled === 1, "Clicking 撤销此改 must call POST /api/runs/{id}/undo");
  await dock.getByText("上野恩赐公园").waitFor();

  // Wave 6: Wishlist tab — add food & sight items, persist via PUT /workspace, schedule to Day 1.
  await dock.getByRole("tab", { name: /候选池/ }).click();
  await dock.getByRole("textbox", { name: "输入候选景点或美食" }).fill("一兰拉面");
  await dock.getByRole("combobox", { name: "候选分类" }).selectOption("food");
  await dock.getByRole("button", { name: "加入候选池" }).click();
  await dock.getByRole("textbox", { name: "输入候选景点或美食" }).fill("银座");
  await dock.getByRole("combobox", { name: "候选分类" }).selectOption("sight");
  await dock.getByRole("button", { name: "加入候选池" }).click();
  await dock.getByText("一兰拉面").waitFor();
  await dock.getByText("银座").waitFor();
  check(workspaceDoc.wishlist.length === 2, "Wishlist additions must persist via PUT /workspace");

  // Batch delete via WishlistPanel must perform a single PUT /workspace removing all selected items.
  await dock.getByRole("textbox", { name: "输入候选景点或美食" }).fill("涩谷展望台");
  await dock.getByRole("button", { name: "加入候选池" }).click();
  await dock.getByRole("textbox", { name: "输入候选景点或美食" }).fill("筑地市场");
  await dock.getByRole("button", { name: "加入候选池" }).click();
  await dock.getByText("筑地市场").waitFor();
  const putsBeforeBatchDelete = workspacePutCount;
  await dock.locator(".wishlist-card").filter({ hasText: "涩谷展望台" }).locator("strong").click({ modifiers: ["Control"] });
  await dock.locator(".wishlist-card").filter({ hasText: "筑地市场" }).locator("strong").click({ modifiers: ["Control"] });
  await dock.getByRole("region", { name: "批量操作选中的候选项" }).getByRole("button", { name: "批量移除" }).click();
  await page.waitForFunction((expected) => document.querySelectorAll(".wishlist-card").length === expected, 2);
  check(
    workspacePutCount === putsBeforeBatchDelete + 1 && workspaceDoc.wishlist.length === 2,
    `Batch delete must perform 1 serialized PUT, got ${workspacePutCount - putsBeforeBatchDelete} PUT(s), remaining=${workspaceDoc.wishlist.length}`,
  );
  const schedulePost = page.waitForResponse(
    (res) => res.url().endsWith("/api/runs") && res.request().method() === "POST",
  );
  await dock.locator(".wishlist-card").filter({ hasText: "一兰拉面" }).getByRole("button", { name: "排入第1天" }).click();
  await schedulePost;
  await page.getByText("已按候选池/拖拽操作完成第1次局部调整。").waitFor();
  check(
    createdRunPayloads.some((p) => String(p.query || "").includes("第1天把「一兰拉面」加入行程，作为餐饮美食安排")),
    `Expected wishlist add prompt in POST /api/runs, got: ${JSON.stringify(createdRunPayloads)}`,
  );

  // Wave 9: RedNote preview shows real snippet & expandable detail, plus multi-select batch adopt.
  const rnCard = page.locator('article[aria-label="小红书返回结果"]').first();
  await rnCard.getByText("早上8点前先拍雷门再逛仲见世商店街").waitFor();
  await rnCard.getByRole("button", { name: "展开内容" }).first().click();
  await rnCard.getByText("拍完雷门沿仲见世步行前往隅田公园顺路看晴空塔").waitFor();
  await rnCard.getByRole("checkbox", { name: "选择 浅草寺清晨错峰路线" }).check();
  await rnCard.getByRole("checkbox", { name: "选择 谷中银座下町美食散策" }).check();
  const batchPost = page.waitForResponse(
    (res) => res.url().endsWith("/api/runs") && res.request().method() === "POST",
  );
  await rnCard.getByRole("button", { name: "批量采纳 (2)" }).click();
  await batchPost;
  await page.getByText("已按候选池/拖拽操作完成第2次局部调整。").waitFor();
  check(
    createdRunPayloads.some(
      (p) =>
        String(p.query || "").includes("批量参考以下 2 篇小红书攻略笔记") &&
        String(p.query || "").includes("浅草寺清晨错峰路线") &&
        String(p.query || "").includes("谷中银座下町美食散策"),
    ),
    `Expected batch adopt prompt with both selected titles in POST /api/runs, got: ${JSON.stringify(createdRunPayloads)}`,
  );

  // Wave 1: Booking import box & skip_memory toggle in composer.
  await page.getByRole("button", { name: "工具与@" }).click();
  await page.getByRole("button", { name: "导入凭证/口令" }).click();
  const importTextarea = page.getByRole("textbox", { name: "已预订凭证或分享内容" });
  await importTextarea.waitFor();
  await page.getByRole("button", { name: "取消" }).click();
  const skipMemToggle = page.getByRole("checkbox", { name: /不带入个人记忆/ });
  await skipMemToggle.check();
  check(await skipMemToggle.isChecked(), "skip_memory checkbox should be checked");

  // Wave 2: A/B Compare Dialog (accessible from status pill popover).
  await page.locator(".apple-status-pill").click();
  await page.getByRole("dialog", { name: "运行状态与更多操作" }).getByRole("button", { name: "A / B 方案对比" }).click();
  const compareDialog = page.getByRole("dialog", { name: "A / B 行程方案对比" });
  await compareDialog.waitFor();
  await compareDialog.getByText("参考总预算").waitFor();
  await compareDialog.getByRole("button", { name: "关闭A / B 行程方案对比" }).click();

  // Open Inspector -> Overview inline edit Escape isolation + Days tab -> Wishlist strip + Drag-and-drop reorder + Portable Today View.
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  await page.getByRole("button", { name: "行内编辑行程标题" }).click();
  const titleEditor = page.getByRole("textbox", { name: "行内编辑行程标题" });
  await titleEditor.waitFor();
  await page.keyboard.press("Escape");
  await titleEditor.waitFor({ state: "detached" });
  check(await page.locator("#itinerary-panel").isVisible(), "Escape inside InlineEditable must not close Inspector");

  // CommandPalette Escape isolation while Inspector is open.
  await page.keyboard.press("Control+k");
  const cmdDialog = page.getByRole("dialog", { name: "全局命令面板" });
  await cmdDialog.waitFor();
  await page.keyboard.press("Escape");
  await cmdDialog.waitFor({ state: "detached" });
  check(await page.locator("#itinerary-panel").isVisible(), "Escape inside CommandPalette must not close Inspector");

  await page.getByRole("tab", { name: "逐日", exact: true }).click();
  await page.getByRole("button", { name: "+30分" }).first().waitFor();
  await page.getByRole("region", { name: "候选池快捷排程" }).waitFor();
  const dragSource = page.locator('#itinerary-panel [data-draggable-item="晴空塔展望台"]');
  const dragTarget = page.locator('#itinerary-panel [data-draggable-item="浅草寺"]');
  const reorderPost = page.waitForResponse(
    (res) => res.url().endsWith("/api/runs") && res.request().method() === "POST",
  );
  await dragSource.dragTo(dragTarget);
  await reorderPost;
  check(
    createdRunPayloads.some((p) => String(p.query || "").includes("第1天调整顺序：把「晴空塔展望台」移到「浅草寺」")),
    `Expected DnD reorder prompt in POST /api/runs, got: ${JSON.stringify(createdRunPayloads)}`,
  );
  await page.getByRole("tab", { name: "便携单日模式" }).click();
  await page.locator(".portable-today-view").waitFor();
  await page.locator(".portable-day-tabs button").first().click();
  await page.locator(".portable-today-view").getByRole("button", { name: "雨天室内 Plan B" }).waitFor();

  // Wave 4 & 5: Budget tab -> Overseas CurrencyConverterCard & live FX refresh.
  await page.getByRole("tab", { name: "预算", exact: true }).click();
  const fxCard = page.getByRole("region", { name: "参考汇率换算器" });
  await fxCard.waitFor();
  await fxCard.getByText(/境外参考汇率换算 · 日元（JPY）/).waitFor();
  await fxCard.getByRole("button", { name: "更新参考牌价" }).click();
  await fxCard.getByText(/联网参考汇率，采集于/).waitFor();
  check(fxRefreshCalled === 1, "Clicking 更新参考牌价 must call GET /api/fx/rates?refresh=1");
  const currency = fxCard.getByRole("combobox", { name: "选择换算币种" });
  await currency.selectOption("USD");
  await fxCard.getByText(/静态参考汇率/).waitFor();
  check(await fxCard.getByText(/采集于/).count() === 0, "Static USD must not use the live JPY timestamp");
  await currency.selectOption("JPY");

  // Wave 2 & 4: Prepare tab -> Overseas Smart Checklist + Multi-person AA Split.
  await page.getByRole("tab", { name: "准备", exact: true }).click();
  await page.getByRole("button", { name: "按行程智能生成" }).click();
  await page.getByText(/Visit Japan Web/).waitFor();
  await page.getByText(/eSIM/).waitFor();

  const companionInput = page.getByRole("textbox", { name: "新增同行成员" });
  await companionInput.fill("Alice");
  await page.locator(".prep-companion-add button").click();
  await companionInput.fill("Bob");
  await page.locator(".prep-companion-add button").click();

  await page.getByPlaceholder("例如：第一晚住宿").fill("寿司晚餐");
  await page.getByPlaceholder("0.00").fill("200");
  await page.getByRole("button", { name: "记录支出" }).click();
  await page.getByText(/AA 结算汇总/).waitFor();
  await page.getByText(/Bob → Alice/).waitFor();

  // Wave 1 & 4: Verify TripPreparation survives unmounted wishlist mutation without false conflict, then open SettingsDialog.
  await page.getByRole("button", { name: "关闭行程详情", exact: true }).click();
  await dock.getByRole("tab", { name: /候选池/ }).click();
  await dock.getByRole("textbox", { name: "输入候选景点或美食" }).fill("浅草雷门");
  await dock.getByRole("button", { name: "加入候选池" }).click();
  await dock.getByText("浅草雷门").waitFor();
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  await page.getByRole("tab", { name: "准备", exact: true }).click();
  await page.getByText(/Bob → Alice/).waitFor();
  check(
    (await page.locator('.preparation-view .panel-error[role="alert"]').count()) === 0,
    "Wishlist update while TripPreparation is unmounted must not trigger false-positive conflict alert",
  );
  await page.getByRole("button", { name: "关闭行程详情", exact: true }).click();
  await page.getByRole("button", { name: "规划设置", exact: true }).click();
  const settingsDialog = page.getByRole("dialog", { name: "规划设置" });
  await settingsDialog.waitFor();
  await settingsDialog.getByText("偏好靠窗座位").waitFor();
  await settingsDialog.getByText("个人 Token 与费用统计").waitFor();
  await settingsDialog.getByText("6,300").first().waitFor();
  await settingsDialog.getByText("¥0.0120").first().waitFor();

  await settingsDialog.getByRole("textbox", { name: "新增个人记忆内容" }).fill("不吃生冷海鲜");
  await settingsDialog.locator(".memory-form button[type='submit']").click();
  await settingsDialog.getByText("不吃生冷海鲜").waitFor();

  check(errors.length === 0, errors.join("; "));
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  await page.screenshot({ path: `${outDir}/wave-features.png`, fullPage: true });
  return { passed: true, undoCalled, fxRefreshCalled };
}
