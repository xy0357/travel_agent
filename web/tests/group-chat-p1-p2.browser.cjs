async (page) => {
  const check = (ok, message) => {
    if (!ok) throw new Error(message);
  };
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));

  const itineraryTurn1 = {
    answer: "概览：苏州1天行程已安排好，返程 G9504（¥45），总预算 ¥700。",
    request_summary: {
      origin: "上海",
      destination: "苏州",
      start_date: "2026-11-21",
      end_date: "2026-11-21",
      travelers: 1,
      budget_cny: 800,
    },
    transport: [
      {
        mode: "rail",
        from_name: "苏州南",
        to_name: "上海松江",
        duration_min: 15,
        fare_cny: 45,
        departure_window: "20:55-21:10",
        summary: "返程高铁 G9504（苏州南 → 上海松江）",
        source: { kind: "tool", tool: "rail__get-tickets", evidence_id: "rail_call_1" },
      },
    ],
    days: [
      {
        date: "2026-11-21",
        items: [
          { title: "拙政园", time_slot: "09:30-11:30", duration_min: 120, source: { kind: "tool" } },
          { title: "平江路", time_slot: "14:00-17:00", duration_min: 180, source: { kind: "tool" } },
        ],
      },
    ],
    budget_estimate: {
      total_cny: 700,
      breakdown: [
        { item: "往返高铁二等座", amount_cny: 85, calculation: "¥40 + ¥45" },
        { item: "门票与餐饮估算", amount_cny: 615 },
      ],
    },
    unconfirmed: [],
  };

  const itineraryTurn3 = {
    ...itineraryTurn1,
    answer: "已采用 G7016（苏州站 20:30 → 上海虹桥 21:01），总预算调整为 ¥680。",
    transport: [
      {
        mode: "rail",
        from_name: "苏州站",
        to_name: "上海虹桥",
        duration_min: 31,
        fare_cny: 40,
        departure_window: "20:30-21:01",
        summary: "返程高铁 G7016（苏州站 → 上海虹桥）",
        source: { kind: "tool", tool: "rail__get-tickets", evidence_id: "rail_call_3" },
      },
    ],
    budget_estimate: {
      total_cny: 680,
      breakdown: [
        { item: "往返高铁二等座", amount_cny: 80, calculation: "¥40 + ¥40" },
        { item: "门票与餐饮估算", amount_cny: 600 },
      ],
    },
  };

  const eventsTurn1 = [
    { event: "run_start", run_id: "p1p2-turn-1", ts: "2026-11-21T08:00:00Z" },
    {
      event: "tool_result",
      run_id: "p1p2-turn-1",
      call_id: "rail_call_1",
      name: "rail__get-tickets",
      ok: true,
      latency_ms: 410,
      tool_card: {
        card_type: "rail",
        persona: "12306",
        headline: "G9504，苏州南 20:55 至 上海松江 21:10，二等座 ¥45/人",
        total_count: 1,
        replyable: true,
        items: [
          {
            id: "rail-g9504-t1",
            title: "G9504",
            train_code: "G9504",
            subtitle: "苏州南 20:55 至 上海松江 21:10",
            seat: "二等座",
            price: "¥45/人",
            fare_cny: 45,
          },
        ],
      },
      ts: "2026-11-21T08:00:02Z",
    },
    {
      event: "tool_result",
      run_id: "p1p2-turn-1",
      call_id: "rednote_call_1",
      name: "rednote__search_notes",
      ok: true,
      latency_ms: 520,
      tool_card: {
        card_type: "rednote",
        persona: "小红书",
        headline: "找到 1 篇平江路评弹茶馆笔记",
        total_count: 1,
        replyable: true,
        items: [{ id: "rn-pj-1", title: "平江路评弹茶馆精选", meta: "赞 320" }],
      },
      ts: "2026-11-21T08:00:03Z",
    },
    {
      event: "output_validated",
      run_id: "p1p2-turn-1",
      schema_ok: true,
      evidence_status: "passed",
      experience_status: "complete",
      adopted_call_ids: ["rail_call_1"],
      validated_call_ids: ["rail_call_1"],
      adopted_trains: [{ train_code: "G9504", from_name: "苏州南", to_name: "上海松江", fare_cny: 45, evidence_id: "rail_call_1" }],
      ts: "2026-11-21T08:00:05Z",
    },
    { event: "run_end", run_id: "p1p2-turn-1", status: "submitted", ts: "2026-11-21T08:00:06Z" },
  ];

  const eventsTurn2 = [
    { event: "run_start", run_id: "p1p2-turn-2", mode: "direct_tool", target_persona: "12306", ts: "2026-11-21T08:01:00Z" },
    {
      event: "tool_result",
      run_id: "p1p2-turn-2",
      call_id: "direct_rail_2",
      name: "rail__get-tickets",
      ok: true,
      latency_ms: 340,
      tool_card: {
        card_type: "rail",
        persona: "12306",
        headline: "共 2 趟可选车次（首推参考：G9504）",
        total_count: 2,
        replyable: true,
        items: [
          {
            id: "direct-g9504",
            title: "G9504",
            train_code: "G9504",
            subtitle: "苏州南 20:55 至 上海松江 21:10",
            seat: "二等座",
            price: "¥45/人",
            fare_cny: 45,
          },
          {
            id: "direct-g7016",
            title: "G7016",
            train_code: "G7016",
            subtitle: "苏州站 20:30 至 上海虹桥 21:01",
            seat: "二等座",
            price: "¥40/人",
            fare_cny: 40,
          },
        ],
      },
      ts: "2026-11-21T08:01:01Z",
    },
    { event: "run_end", run_id: "p1p2-turn-2", mode: "direct_tool", status: "finished", ts: "2026-11-21T08:01:02Z" },
  ];

  const eventsTurn3 = [
    {
      event: "run_start",
      run_id: "p1p2-turn-3",
      reply_to: { call_id: "direct_rail_2", persona: "12306", card_type: "rail", summary: "12306 · G7016，苏州站 20:30 至 上海虹桥 21:01，二等座 ¥40/人" },
      ts: "2026-11-21T08:02:00Z",
    },
    {
      event: "tool_result",
      run_id: "p1p2-turn-3",
      call_id: "rail_call_3",
      name: "rail__get-tickets",
      ok: true,
      latency_ms: 280,
      tool_card: {
        card_type: "rail",
        persona: "12306",
        headline: "G7016，苏州站 20:30 至 上海虹桥 21:01，二等座 ¥40/人",
        total_count: 1,
        replyable: true,
        items: [
          {
            id: "rail-g7016-t3",
            title: "G7016",
            train_code: "G7016",
            subtitle: "苏州站 20:30 至 上海虹桥 21:01",
            seat: "二等座",
            price: "¥40/人",
            fare_cny: 40,
          },
        ],
      },
      ts: "2026-11-21T08:02:01Z",
    },
    {
      event: "itinerary_diff",
      run_id: "p1p2-turn-3",
      diff: {
        headline: "校验器 · 已更新返程车次与预算",
        items: [{ section: "return_rail", label: "返程高铁", detail: "返程改用 G7016（苏州站 → 上海虹桥）" }],
        budget_before: 700,
        budget_after: 680,
        changed_sections: ["return_rail", "budget"],
      },
      ts: "2026-11-21T08:02:02Z",
    },
    {
      event: "output_validated",
      run_id: "p1p2-turn-3",
      schema_ok: true,
      evidence_status: "passed",
      experience_status: "complete",
      adopted_call_ids: ["rail_call_3"],
      validated_call_ids: ["rail_call_3"],
      adopted_trains: [{ train_code: "G7016", from_name: "苏州站", to_name: "上海虹桥", fare_cny: 40, evidence_id: "rail_call_3" }],
      ts: "2026-11-21T08:02:03Z",
    },
    { event: "run_end", run_id: "p1p2-turn-3", status: "submitted", ts: "2026-11-21T08:02:04Z" },
  ];

  const createdPayloads = [];
  let turnIndex = 0;
  let timelineCalls = 0;
  let enrichmentCalls = 0;
  let enrichmentRetryCalls = 0;
  let bgFinished = false;
  let bgRetried = false;

  const eventsTurn1Bg = [
    {
      event: "tool_call",
      run_id: "p1p2-turn-1",
      call_id: "bg_dd_1",
      name: "data__diandian_ask",
      target_persona: "点点",
      call_summary: "后台向点点了解当地玩法与避坑提示",
      mode: "background_enrichment",
      ts: "2026-11-21T08:00:08Z",
    },
    {
      event: "tool_result",
      run_id: "p1p2-turn-1",
      call_id: "bg_dd_1",
      name: "data__diandian_ask",
      ok: true,
      latency_ms: 1200,
      mode: "background_enrichment",
      tool_card: {
        card_type: "diandian",
        persona: "点点",
        headline: "拙政园建议 7:30 错峰入园，平江路适合下午漫步",
        total_count: 1,
        replyable: true,
        items: [{ id: "dd-0", title: "当地建议摘要", subtitle: "拙政园错峰入园" }],
      },
      guide_highlights: [
        {
          id: "hl_bg_dd_1_0",
          call_id: "bg_dd_1",
          persona: "点点",
          category: "tip",
          title: "拙政园建议 7:30 错峰入园",
          summary: "拙政园建议 7:30 错峰入园，平江路适合下午漫步",
          adoptable: false,
          adopt_label: "",
        },
      ],
      ts: "2026-11-21T08:00:09Z",
    },
    {
      event: "tool_result",
      run_id: "p1p2-turn-1",
      call_id: "bg_rn_fail",
      name: "rednote__search_notes",
      ok: false,
      error_code: "RESEARCH_TIMEOUT",
      detail: "小红书搜索暂时超时",
      mode: "background_enrichment",
      ts: "2026-11-21T08:00:09Z",
    },
    {
      event: "agent_progress",
      run_id: "p1p2-turn-1",
      label: "点点已完成后台攻略补充，可点击卡片「采用到行程」",
      detail: "点点已完成后台攻略补充，可点击卡片「采用到行程」",
      status: "success",
      mode: "background_enrichment_done",
      ts: "2026-11-21T08:00:10Z",
    },
  ];
  const eventsTurn1BgRetry = [
    {
      event: "tool_result",
      run_id: "p1p2-turn-1",
      call_id: "bg_rn_ok",
      name: "rednote__search_notes",
      ok: true,
      latency_ms: 680,
      mode: "background_enrichment",
      tool_card: {
        card_type: "rednote",
        persona: "小红书",
        headline: "苏州松鹤楼苏帮菜攻略",
        total_count: 1,
        replyable: true,
        items: [{ id: "rn-shl", title: "松鹤楼" }],
      },
      guide_highlights: [
        {
          id: "hl_bg_rn_ok_0",
          call_id: "bg_rn_ok",
          persona: "小红书",
          category: "food",
          title: "松鹤楼",
          summary: "百年苏帮菜老字号，可安排午间顺路品尝",
          adoptable: true,
          adopt_label: "松鹤楼",
        },
      ],
      ts: "2026-11-21T08:00:12Z",
    },
    {
      event: "agent_progress",
      run_id: "p1p2-turn-1",
      label: "点点、小红书已完成后台攻略补充，可点击卡片「采用到行程」",
      detail: "点点、小红书已完成后台攻略补充，可点击卡片「采用到行程」",
      status: "success",
      mode: "background_enrichment_done",
      ts: "2026-11-21T08:00:13Z",
    },
  ];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const json = (body, status = 200) =>
      route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });

    if (path === "/api/models") {
      return json({
        default_profile: "qwen-local",
        models: [{ id: "qwen-local", label: "本地模型 · qwen3.5", model: "qwen3.5:4b-64k", configured: true }],
      });
    }
    if (path === "/api/sessions") {
      if (turnIndex === 0) return json({ sessions: [] });
      return json({
        sessions: [
          {
            session_id: "p1p2-session",
            title: "上海出发去苏州1天，预算800",
            destination: "苏州",
            days: 1,
            run_count: turnIndex,
            latest_run_id: `p1p2-turn-${turnIndex}`,
            latest_status: turnIndex === 2 ? "finished" : "submitted",
            updated_at: "2026-11-21T08:05:00Z",
          },
        ],
      });
    }
    if (path === "/api/sessions/p1p2-session/timeline") {
      timelineCalls += 1;
      return json({
        session_id: "p1p2-session",
        title: "上海出发去苏州1天，预算800",
        run_count: 3,
        latest_run_id: "p1p2-turn-3",
        latest_status: "submitted",
        destination_hint: "苏州",
        destination_images: [],
        itinerary: itineraryTurn3,
        runs: [
          { run_id: "p1p2-turn-1", status: "submitted", query: "苏州1天，预算800", answer: itineraryTurn1.answer, model_profile: "qwen-local", created_at: "2026-11-21T08:00:00Z", ended_at: "2026-11-21T08:00:06Z", has_itinerary: true },
          { run_id: "p1p2-turn-2", status: "finished", query: "@12306 查明晚 20:00 后苏州到上海虹桥的二等座", answer: "12306 已单独回复，右侧行程保持不变。", model_profile: "qwen-local", created_at: "2026-11-21T08:01:00Z", ended_at: "2026-11-21T08:01:02Z", has_itinerary: false },
          { run_id: "p1p2-turn-3", status: "submitted", query: "@本地模型 改用这班车次（G7016）更新行程", answer: itineraryTurn3.answer, model_profile: "qwen-local", created_at: "2026-11-21T08:02:00Z", ended_at: "2026-11-21T08:02:04Z", has_itinerary: true, reply_to: createdPayloads[2]?.reply_to },
        ],
        messages: [
          { id: "h-u1", role: "user", content: "苏州1天，预算800", created_at: "2026-11-21T08:00:00Z", run_id: "p1p2-turn-1" },
          { id: "h-a1", role: "assistant", content: itineraryTurn1.answer, created_at: "2026-11-21T08:00:06Z", run_id: "p1p2-turn-1" },
          { id: "h-u2", role: "user", content: "@12306 查明晚 20:00 后苏州到上海虹桥的二等座", created_at: "2026-11-21T08:01:00Z", run_id: "p1p2-turn-2" },
          { id: "h-a2", role: "assistant", content: "12306 已单独回复，右侧行程保持不变。", created_at: "2026-11-21T08:01:02Z", run_id: "p1p2-turn-2" },
          { id: "h-u3", role: "user", content: "@本地模型 改用这班车次（G7016）更新行程", created_at: "2026-11-21T08:02:00Z", run_id: "p1p2-turn-3", reply_to: createdPayloads[2]?.reply_to },
          { id: "h-a3", role: "assistant", content: itineraryTurn3.answer, created_at: "2026-11-21T08:02:04Z", run_id: "p1p2-turn-3" },
        ],
        events: [...eventsTurn1, ...eventsTurn1Bg, ...(bgRetried ? eventsTurn1BgRetry : []), ...eventsTurn2, ...eventsTurn3],
      });
    }
    if (path === "/api/runs" && request.method() === "POST") {
      const payload = request.postDataJSON();
      createdPayloads.push(payload);
      turnIndex += 1;
      return json({ run_id: `p1p2-turn-${turnIndex}`, session_id: "p1p2-session", status: "queued" }, 202);
    }
    if (path === "/api/runs/p1p2-turn-1/enrichment/retry" && request.method() === "POST") {
      enrichmentRetryCalls += 1;
      bgRetried = true;
      return json({
        run_id: "p1p2-turn-1",
        background_enrichment: {
          status: "running",
          personas: ["小红书"],
          active_persona: "小红书",
          active_tool: "rednote__search_notes",
          label: "小红书正在后台搜索攻略笔记",
          elapsed_ms: 150,
          succeeded: ["点点"],
          failed: [],
        },
      }, 202);
    }
    if (path === "/api/runs/p1p2-turn-1/events") {
      const body = eventsTurn1.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e)}\n\n`).join("");
      return route.fulfill({ contentType: "text/event-stream", body });
    }
    if (path === "/api/runs/p1p2-turn-2/events") {
      const body = eventsTurn2.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e)}\n\n`).join("");
      return route.fulfill({ contentType: "text/event-stream", body });
    }
    if (path === "/api/runs/p1p2-turn-3/events") {
      const body = eventsTurn3.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e)}\n\n`).join("");
      return route.fulfill({ contentType: "text/event-stream", body });
    }
    if (path === "/api/runs/p1p2-turn-1") {
      return json({
        run_id: "p1p2-turn-1",
        session_id: "p1p2-session",
        query: "苏州1天，预算800",
        destination_hint: "苏州",
        status: "submitted",
        answer: itineraryTurn1.answer,
        itinerary: itineraryTurn1,
        events: eventsTurn1,
        background_enrichment: bgFinished
          ? { status: "done", personas: ["点点"], succeeded: ["点点"], failed: [], elapsed_ms: 1200 }
          : {
              status: "running",
              personas: ["点点"],
              active_persona: "点点",
              active_tool: "data__diandian_ask",
              label: "点点正在后台整理当地玩法与避坑攻略",
              elapsed_ms: 800,
              succeeded: [],
              failed: [],
            },
      });
    }
    if (path === "/api/runs/p1p2-turn-1/enrichment/events") {
      enrichmentCalls += 1;
      bgFinished = true;
      const streamEvents = bgRetried ? eventsTurn1BgRetry : eventsTurn1Bg;
      const body = streamEvents
        .map((e, idx) => `id: ${idx + 1}\nevent: ${e.event}\ndata: ${JSON.stringify(e)}\n\n`)
        .join("");
      return route.fulfill({ contentType: "text/event-stream", body });
    }
    if (path === "/api/runs/p1p2-turn-2") {
      return json({
        run_id: "p1p2-turn-2",
        session_id: "p1p2-session",
        query: "@12306 查明晚 20:00 后苏州到上海虹桥的二等座",
        status: "finished",
        answer: "12306 已单独回复，右侧行程保持不变。",
        itinerary: null,
        events: eventsTurn2,
      });
    }
    if (path === "/api/runs/p1p2-turn-3") {
      return json({
        run_id: "p1p2-turn-3",
        session_id: "p1p2-session",
        query: createdPayloads[2]?.query ?? "@本地模型 改用这班车次（G7016）更新行程",
        reply_to: createdPayloads[2]?.reply_to,
        status: "submitted",
        answer: itineraryTurn3.answer,
        itinerary: itineraryTurn3,
        events: eventsTurn3,
      });
    }
    return json({});
  });

  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("http://127.0.0.1:5173", { waitUntil: "networkidle" });

  // Turn 1: generate initial plan.
  await page.getByRole("textbox", { name: "输入旅行需求" }).fill("苏州1天，预算800");
  await page.waitForFunction(() => !document.querySelector(".send-button")?.disabled);
  await page.getByRole("button", { name: "发送消息" }).click();

  const dock = page.locator('aside[aria-label="当前行程实时看板"]');
  await dock.getByText("苏州 · 1 天").waitFor();
  await dock.getByText("¥700").first().waitFor();
  await page.locator('[data-background-enrichment="true"] [data-call-id="bg_dd_1"]').waitFor();
  await page.locator('[data-background-enrichment="true"]').getByRole("button", { name: "采用到行程" }).waitFor();
  check(enrichmentCalls >= 1, "Turn 1 must subscribe to /api/runs/{id}/enrichment/events");

  // Phase 0.2 + P5: retry failed background小红书 source -> error card clears, recovered card + dock guide panel render.
  const retryBtn = page.locator('[data-retry-enrichment="小红书"]');
  await retryBtn.waitFor();
  await retryBtn.click();
  await page.locator('[data-background-enrichment="true"] [data-call-id="bg_rn_ok"]').waitFor();
  check(enrichmentRetryCalls === 1, "Clicking Retry must invoke POST /api/runs/{id}/enrichment/retry");
  check((await page.locator('[data-retry-enrichment="小红书"]').count()) === 0, "Stale error card must clear after recovery");
  await dock.locator(".dock-guide-panel").waitFor();
  await dock.locator(".dock-guide-panel").getByText("松鹤楼").waitFor();
  await dock.locator(".dock-guide-panel").getByRole("button", { name: "并入行程" }).first().waitFor();
  await dock.getByRole("button", { name: "分享与导出" }).click();
  const exportPopover = page.getByRole("dialog", { name: "分享与导出行程" });
  await exportPopover.locator('a[href*="/export/ics"]').waitFor();
  await exportPopover.locator('a[href*="/export/markdown"]').waitFor();
  await page.keyboard.press("Escape");

  // Turn 2: P1 @12306 direct query preserves right-hand itinerary.
  await page.getByRole("textbox", { name: "输入旅行需求" }).fill("@12306 查明晚 20:00 后苏州到上海虹桥的二等座");
  await page.getByRole("button", { name: "发送消息" }).click();
  await page.locator('[data-call-id="direct_rail_2"]').waitFor();
  await dock.getByText("苏州 · 1 天").waitFor();
  await dock.getByText("¥700").first().waitFor();

  // Turn 3: P2 expand candidates in Turn 2 12306 card and click "改用此项" on G7016.
  const turn2Entry = page.locator('[data-call-id="direct_rail_2"]');
  await turn2Entry.getByRole("button", { name: /展开全部 2 趟候选车次/ }).click();
  const g7016Row = turn2Entry.locator(".candidate-list li").filter({ hasText: "G7016" });
  await g7016Row.getByRole("button", { name: "改用此项" }).click();

  await dock.getByText("¥680").first().waitFor();
  await dock.getByText(/上海虹桥/).first().waitFor();
  check(createdPayloads.length === 3, "Expected 3 run requests");
  check(createdPayloads[2]?.reply_to?.call_id === "direct_rail_2", "One-click adopt must attach reply_to.call_id");
  check(String(createdPayloads[2]?.query || "").includes("G7016"), "One-click adopt must target G7016");

  // P2 bidirectional locate 1: click quote bar -> highlights direct_rail_2 card.
  await page.locator(".user-reply-quote.is-clickable").first().click();
  await page.waitForFunction(() =>
    document.querySelector('[data-call-id="direct_rail_2"]')?.closest(".group-tool-card")?.classList.contains("is-locate-highlight"),
  );

  // P2 bidirectional locate 2: click right dock transport row -> highlights rail_call_3 card.
  await dock.locator(".dock-row-interactive").first().click();
  await page.waitForFunction(() =>
    document.querySelector('[data-call-id="rail_call_3"]')?.closest(".group-tool-card")?.classList.contains("is-locate-highlight"),
  );

  // P2 roster inspect: click non-local-model Bot identity opens dedicated member messages dialog (without scrolling chat).
  await dock.getByRole("tab", { name: /谁在工作/ }).click();
  await dock.locator(".roster-identity-btn").filter({ hasText: "小红书" }).click();
  const memberDialog = page.getByRole("dialog", { name: /小红书/ });
  await memberDialog.waitFor();
  await memberDialog.getByText("小红书").first().waitFor();
  check(
    (await page.locator('[data-persona="小红书"].is-locate-highlight').count()) === 0,
    "Clicking roster member must open popup dialog instead of scrolling/highlighting chat card",
  );
  await memberDialog.getByRole("button", { name: /关闭小红书/ }).click();
  await memberDialog.waitFor({ state: "detached" });

  // P1 + P2 reload restoration + header/sidebar title consistency + turn count & status pill.
  const preReloadHeader = (await page.locator(".conversation-header h1").textContent())?.trim();
  await page.reload({ waitUntil: "networkidle" });
  await page.waitForFunction(() => document.querySelectorAll("section.chat-round").length === 3);
  check(timelineCalls >= 1, "Page reload must restore full conversation from GET /api/sessions/{id}/timeline");
  await page.locator(".user-reply-quote.is-clickable").waitFor();
  await dock.getByText("¥680").first().waitFor();
  await dock.locator(".dock-guide-panel").waitFor();
  const postReloadHeader = (await page.locator(".conversation-header h1").textContent())?.trim();
  check(preReloadHeader === postReloadHeader && postReloadHeader === "苏州 · 1 天旅行计划", `Header title mismatch across reload: ${preReloadHeader} vs ${postReloadHeader}`);

  check(!(await page.locator(".sidebar").isVisible()), "Desktop conversation sidebar must collapse by default after reload");
  await page.getByRole("button", { name: "打开历史导航", exact: true }).click();
  const sessionCard = page.locator(".session-item").first();
  await sessionCard.getByText("苏州 · 1 天").waitFor();
  await sessionCard.getByText("3 轮").waitFor();
  await sessionCard.getByText("已完成").waitFor();
  await page.getByRole("button", { name: "关闭历史导航", exact: true }).click();

  // P6 responsive narrow-screen slide-over drawer: open & close at 820x900 with 0 overflow.
  await page.setViewportSize({ width: 820, height: 900 });
  await dock.getByRole("button", { name: "收起侧边栏" }).click();
  await page.getByRole("button", { name: "打开协作侧栏" }).click();
  await dock.waitFor();
  const drawerPos = await dock.evaluate((el) => getComputedStyle(el).position);
  check(drawerPos === "fixed", `Expected fixed drawer at 820px, got ${drawerPos}`);
  const narrowOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  check(!narrowOverflow, "Narrow-screen slide-over dock drawer must not cause horizontal overflow");
  check(errors.length === 0, errors.join("; "));

  await page.setViewportSize({ width: 1440, height: 960 });
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  await page.screenshot({ path: `${outDir}/group-chat-p1-p2.png`, fullPage: true });
  return { passed: true, turns: 3, timelineCalls, enrichmentCalls, enrichmentRetryCalls };
}
