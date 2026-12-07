async (page) => {
  const check = (ok, message) => {
    if (!ok) throw new Error(message);
  };
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));

  const itineraryTurn1 = {
    answer: "概览：苏州一日行程已就绪，返程暂按 G9504（苏州南 → 上海松江）安排，费用约 ¥700。",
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
        from_name: "上海虹桥",
        to_name: "苏州站",
        duration_min: 28,
        fare_cny: 40,
        departure_window: "08:15-08:43",
        summary: "去程高铁 G7006（上海虹桥 → 苏州站）",
        source: { kind: "tool", tool: "rail__get-tickets", evidence_id: "rail_call_0" },
      },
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
          { title: "平江路", time_slot: "16:30-18:30", duration_min: 120, source: { kind: "tool" } },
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
    answer: "已按要求将返程改到上海虹桥：建议乘坐 G7016（苏州站 20:30 至 上海虹桥 21:01，二等座 ¥40/人），总预算调整为 ¥680。",
    transport: [
      itineraryTurn1.transport[0],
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

  const eventsTurn1InProgress = [
    { event: "run_start", run_id: "sz-turn-1", ts: "2026-11-21T08:00:00Z" },
    {
      event: "llm_reasoning",
      run_id: "sz-turn-1",
      step: 1,
      source: "model",
      text: "先调用 12306 查询苏州与上海间往返车次，再请点点检索平江路玩法与美食避坑。",
      ts: "2026-11-21T08:00:01Z",
    },
    {
      event: "tool_call",
      run_id: "sz-turn-1",
      call_id: "rail_call_0",
      name: "rail__get-tickets",
      target_persona: "12306",
      call_summary: "查 上海→苏州 去程可选车次",
      ts: "2026-11-21T08:00:02Z",
    },
    {
      event: "tool_result",
      run_id: "sz-turn-1",
      call_id: "rail_call_0",
      name: "rail__get-tickets",
      ok: true,
      latency_ms: 420,
      tool_card: {
        card_type: "rail",
        persona: "12306",
        headline: "G7006，上海虹桥 08:15 至 苏州站 08:43，二等座 ¥40/人",
        total_count: 1,
        replyable: true,
        items: [
          {
            id: "rail-g7006",
            title: "G7006",
            train_code: "G7006",
            subtitle: "上海虹桥 08:15 至 苏州站 08:43",
            seat: "二等座",
            price: "¥40/人",
            fare_cny: 40,
          },
        ],
      },
      ts: "2026-11-21T08:00:03Z",
    },
    {
      event: "tool_call",
      run_id: "sz-turn-1",
      call_id: "rail_call_1",
      name: "rail__get-tickets",
      target_persona: "12306",
      call_summary: "查 苏州→上海 返程车次与二等座票价",
      ts: "2026-11-21T08:00:04Z",
    },
    {
      event: "tool_result",
      run_id: "sz-turn-1",
      call_id: "rail_call_1",
      name: "rail__get-tickets",
      ok: true,
      latency_ms: 510,
      tool_card: {
        card_type: "rail",
        persona: "12306",
        headline: "G9504，苏州南 20:55 至 上海松江 21:10，二等座 ¥45/人",
        total_count: 2,
        replyable: true,
        items: [
          {
            id: "rail-g9504",
            title: "G9504",
            train_code: "G9504",
            subtitle: "苏州南 20:55 至 上海松江 21:10",
            seat: "二等座",
            price: "¥45/人",
            fare_cny: 45,
          },
          {
            id: "rail-g7016",
            title: "G7016",
            train_code: "G7016",
            subtitle: "苏州站 20:30 至 上海虹桥 21:01",
            seat: "二等座",
            price: "¥40/人",
            fare_cny: 40,
          },
        ],
      },
      ts: "2026-11-21T08:00:05Z",
    },
    {
      event: "tool_call",
      run_id: "sz-turn-1",
      call_id: "diandian_call_1",
      name: "data__diandian_ask",
      target_persona: "点点",
      call_summary: "检索苏州平江路与避坑美食攻略",
      ts: "2026-11-21T08:00:06Z",
    },
    {
      event: "run_progress",
      run_id: "sz-turn-1",
      phase: "tool_call",
      label: "正在调用工具: data__diandian_ask",
      active_tool: "data__diandian_ask",
      status: "running",
      elapsed_ms: 52700,
      ts: "2026-11-21T08:00:07Z",
    },
  ];

  const eventsTurn1Done = [
    ...eventsTurn1InProgress.filter((item) => item.event !== "run_progress"),
    {
      event: "tool_result",
      run_id: "sz-turn-1",
      call_id: "diandian_call_1",
      name: "data__diandian_ask",
      ok: true,
      latency_ms: 820,
      tool_card: {
        card_type: "diandian",
        persona: "点点",
        headline: "平江路傍晚人流集中，建议走东侧支巷回站。",
        total_count: 1,
        replyable: true,
        items: [{ id: "dd1", title: "平江路错峰动线参考", subtitle: "避开主街拥堵路口，步行衔接地铁 1 号线" }],
      },
      ts: "2026-11-21T08:00:08Z",
    },
    {
      event: "tool_result",
      run_id: "sz-turn-1",
      call_id: "rednote_call_1",
      name: "rednote__search_notes",
      ok: true,
      latency_ms: 610,
      tool_card: {
        card_type: "rednote",
        persona: "小红书",
        headline: "找到平江路实拍游览笔记",
        total_count: 1,
        replyable: true,
        items: [{ id: "rn1", title: "平江路傍晚散步路线", meta: "互动赞藏参考" }],
      },
      ts: "2026-11-21T08:00:09Z",
    },
    {
      event: "output_validated",
      run_id: "sz-turn-1",
      schema_ok: true,
      evidence_status: "passed",
      experience_status: "complete",
      adopted_call_ids: ["rail_call_1", "diandian_call_1"],
      validated_call_ids: ["rail_call_1", "diandian_call_1"],
      adopted_trains: [{ train_code: "G9504", from_name: "苏州南", to_name: "上海松江", fare_cny: 45, evidence_id: "rail_call_1" }],
      ts: "2026-11-21T08:00:10Z",
    },
    { event: "run_end", run_id: "sz-turn-1", status: "submitted", ts: "2026-11-21T08:00:11Z" },
  ];

  const eventsTurn2 = [
    { event: "run_start", run_id: "sz-turn-2", ts: "2026-11-21T08:01:00Z" },
    {
      event: "steer_received",
      run_id: "sz-turn-2",
      query: "@本地模型 返程改到上海虹桥，预算还是 ¥800",
      reply_to: {
        call_id: "rail_call_1",
        tool: "rail__get-tickets",
        persona: "12306",
        card_type: "rail",
        summary: "12306 · G9504，苏州南 20:55 至 上海松江 21:10，二等座 ¥45/人",
      },
      ts: "2026-11-21T08:01:00Z",
    },
    {
      event: "thinking_delta",
      run_id: "sz-turn-2",
      phase: "thinking",
      text: "先查到上海虹桥的返程，再确认平江路回站路线。",
      ts: "2026-11-21T08:01:01Z",
    },
  ];

  const eventsTurn3 = [
    { event: "run_start", run_id: "sz-turn-3", ts: "2026-11-21T08:02:00Z" },
    {
      event: "agent_progress",
      run_id: "sz-turn-3",
      label: "已按新要求接管规划",
      detail: "已收到插话新要求：优先从苏州站发往上海虹桥，并同步刷新接驳与费用小计。",
      pending_sections: ["return_rail", "transfer", "budget"],
      superseded_run_id: "sz-turn-2",
      status: "running",
      ts: "2026-11-21T08:02:00Z",
    },
    {
      event: "llm_reasoning",
      run_id: "sz-turn-3",
      step: 1,
      source: "model",
      text: "采用苏州站 20:30 发往上海虹桥的 G7016（¥40/人），核对总预算由 ¥700 降至 ¥680。",
      ts: "2026-11-21T08:02:01Z",
    },
    {
      event: "tool_result",
      run_id: "sz-turn-3",
      call_id: "rail_call_3",
      name: "rail__get-tickets",
      ok: true,
      tool_card: {
        card_type: "rail",
        persona: "12306",
        headline: "G7016，苏州站 20:30 至 上海虹桥 21:01，二等座 ¥40/人",
        total_count: 1,
        replyable: true,
        items: [
          {
            id: "rail-g7016-updated",
            title: "G7016",
            train_code: "G7016",
            subtitle: "苏州站 20:30 至 上海虹桥 21:01",
            seat: "二等座",
            price: "¥40/人",
            fare_cny: 40,
          },
        ],
      },
      ts: "2026-11-21T08:02:02Z",
    },
    {
      event: "output_validated",
      run_id: "sz-turn-3",
      schema_ok: true,
      evidence_status: "passed",
      experience_status: "complete",
      adopted_call_ids: ["rail_call_3"],
      validated_call_ids: ["rail_call_3"],
      adopted_trains: [{ train_code: "G7016", from_name: "苏州站", to_name: "上海虹桥", fare_cny: 40, evidence_id: "rail_call_3" }],
      ts: "2026-11-21T08:02:03Z",
    },
    {
      event: "itinerary_diff",
      run_id: "sz-turn-3",
      diff: {
        headline: "已核验并更新当前行程（返程车次、费用小计）",
        items: [
          {
            section: "return_rail",
            label: "返程车次",
            before: "苏州南 → 上海松江",
            after: "苏州站 → 上海虹桥",
            detail: "返程车次：G9504（上海松江 ¥45） → G7016（上海虹桥 ¥40）",
          },
          {
            section: "budget",
            label: "费用小计",
            before: "¥700",
            after: "¥680",
            detail: "预计总花费：¥700 → ¥680",
          },
        ],
        budget_before: 700,
        budget_after: 680,
        changed_sections: ["return_rail", "budget"],
      },
      ts: "2026-11-21T08:02:04Z",
    },
    { event: "run_end", run_id: "sz-turn-3", status: "submitted", ts: "2026-11-21T08:02:05Z" },
  ];

  const createdPayloads = [];
  let steerCount = 0;
  let turnIndex = 0;
  let turn1SseCount = 0;
  let turn1ReadCount = 0;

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
      return json({ sessions: [] });
    }
    if (path === "/api/runs") {
      if (request.method() === "POST") {
        createdPayloads.push(request.postDataJSON());
        turnIndex += 1;
        const runId = turnIndex === 1 ? "sz-turn-1" : "sz-turn-2";
        return json({ run_id: runId, session_id: "sz-session", status: "queued" }, 202);
      }
      return json({ runs: [] });
    }
    if (path === "/api/runs/sz-turn-2/steer" && request.method() === "POST") {
      steerCount += 1;
      const body = request.postDataJSON();
      check(body.query.includes("苏州站"), "Steer request must include latest instruction");
      return json(
        {
          steered: true,
          previous_run_id: "sz-turn-2",
          pending_sections: ["return_rail", "transfer", "budget"],
          ack_message: "已收到新要求。当前行程的返程车次、回站接驳、交通小计已标为「重新查询中」，原有结果保留在历史消息里。",
          run: {
            run_id: "sz-turn-3",
            session_id: "sz-session",
            query: body.query,
            status: "queued",
            created_at: "2026-11-21T08:02:00Z",
          },
        },
        202,
      );
    }
    if (path === "/api/runs/sz-turn-1/events") {
      turn1SseCount += 1;
      const batch = turn1SseCount === 1 ? eventsTurn1InProgress : eventsTurn1Done;
      const body = batch.map((item) => `event: ${item.event}\ndata: ${JSON.stringify(item)}\n\n`).join("");
      return route.fulfill({ contentType: "text/event-stream", body: `retry: 500\n\n${body}` });
    }
    if (path === "/api/runs/sz-turn-2/events") {
      const body = eventsTurn2.map((item) => `event: ${item.event}\ndata: ${JSON.stringify(item)}\n\n`).join("");
      return route.fulfill({ contentType: "text/event-stream", body });
    }
    if (path === "/api/runs/sz-turn-3/events") {
      const body = eventsTurn3.map((item) => `event: ${item.event}\ndata: ${JSON.stringify(item)}\n\n`).join("");
      return route.fulfill({ contentType: "text/event-stream", body });
    }
    if (path === "/api/runs/sz-turn-1") {
      turn1ReadCount += 1;
      if (turn1ReadCount === 1) {
        return json({
          run_id: "sz-turn-1",
          session_id: "sz-session",
          query: "上海出发去苏州玩1天，预算800元",
          status: "running",
          answer: "",
          itinerary: null,
          events: eventsTurn1InProgress.filter((item) => item.event !== "run_progress"),
        });
      }
      return json({
        run_id: "sz-turn-1",
        session_id: "sz-session",
        query: "上海出发去苏州玩1天，预算800元",
        status: "submitted",
        answer: itineraryTurn1.answer,
        itinerary: itineraryTurn1,
        events: eventsTurn1Done,
      });
    }
    if (path === "/api/runs/sz-turn-2") {
      return json({
        run_id: "sz-turn-2",
        session_id: "sz-session",
        query: "@本地模型 返程改到上海虹桥，预算还是 ¥800",
        status: "running",
        answer: "",
        itinerary: null,
        events: eventsTurn2.filter((item) => item.event !== "thinking_delta"),
      });
    }
    if (path === "/api/runs/sz-turn-3") {
      return json({
        run_id: "sz-turn-3",
        session_id: "sz-session",
        query: "@本地模型 优先20:30前后从苏州站发车到上海虹桥",
        status: "submitted",
        answer: itineraryTurn3.answer,
        itinerary: itineraryTurn3,
        events: eventsTurn3,
      });
    }
    if (path.endsWith("/itinerary")) {
      return json(turnIndex >= 2 && steerCount > 0 ? itineraryTurn3 : itineraryTurn1);
    }
    return json({});
  });

  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("http://127.0.0.1:5173", { waitUntil: "networkidle" });

  // Turn 1 (running phase): right sidebar immediately opens on "谁在工作", chat column stays pure group chat.
  await page.getByRole("textbox", { name: "输入旅行需求" }).fill("上海出发去苏州玩1天，预算800元");
  await page.waitForFunction(() => !document.querySelector(".send-button")?.disabled);
  await page.getByRole("button", { name: "发送消息" }).click();

  const dock = page.locator('aside[aria-label="当前行程实时看板"]');
  await dock.waitFor();
  const activityTab = dock.getByRole("tab", { name: /谁在工作/ });
  const itineraryTab = dock.getByRole("tab", { name: /当前行程/ });
  check((await activityTab.getAttribute("aria-selected")) === "true", "Running chat must start on 谁在工作 tab");

  const spotlight = dock.locator('section[aria-label="当前正在工作"]');
  await spotlight.getByText("点点").first().waitFor();
  await spotlight.getByText("检索苏州平江路与避坑美食攻略").waitFor();
  const chatBodyText = await page.locator(".conversation-chat-column").innerText();
  check(!chatBodyText.includes("data__diandian_ask"), "Raw internal tool name must never appear in chat UI");
  check((await page.locator(".conversation-chat-column .timeline-section").count()) === 0, "Center chat must not render raw EventTimeline");
  check((await dock.locator(".timeline-section").count()) === 1, "Execution timeline moves into right sidebar footer");

  const roster = dock.locator('section[aria-label="群成员状态"]');
  await roster.waitFor();
  await roster.getByText("已回 2 条").first().waitFor();
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  await page.screenshot({ path: `${outDir}/group-chat-working.png`, fullPage: true });

  // Turn 1 completes -> right sidebar auto-switches to "当前行程" tab, and consecutive 12306 results are merged.
  await page.waitForFunction(
    () => document.querySelector('aside[aria-label="当前行程实时看板"] button[role="tab"][aria-selected="true"]')?.textContent?.includes("当前行程"),
  );
  await dock.getByText("苏州 · 1 天").waitFor();
  await dock.getByText("¥700").first().waitFor();

  const railCardsTurn1 = page.locator('article[aria-label="12306返回结果"]');
  check((await railCardsTurn1.count()) === 1, "Consecutive 12306 queries must merge into 1 collapsible Bot card");
  const railCardTurn1 = railCardsTurn1.first();
  await railCardTurn1.getByText("G9504").waitFor();
  await railCardTurn1.getByText("¥45/人").waitFor();
  check(
    (await railCardTurn1.locator(".provenance-track > span.is-done").first().count()) === 1 &&
      (await railCardTurn1.locator(".tool-entry-block").first().locator(".provenance-track > span.is-done").count()) === 3,
    "Adopted Turn 1 rail card must show all 3 completed provenance steps",
  );
  await railCardTurn1.getByRole("button", { name: /已合并 2 次12306查询/ }).click();
  await railCardTurn1.getByText("G7006").waitFor();

  const rednoteCard = page.locator('article[aria-label="小红书返回结果"]').first();
  await rednoteCard.getByText("笔记标题：“平江路傍晚散步路线”").waitFor();

  const firstReasoningToggle = page.locator('section[aria-label="本地模型推理过程"] .trace-reasoning-toggle').first();
  check(
    (await firstReasoningToggle.getAttribute("aria-expanded")) === "true",
    "Latest round reasoning must start expanded",
  );

  // Turn 2: reply to G9504 card, check auto switch back to "谁在工作" & pending banner while streaming thinking.
  await railCardTurn1.getByRole("button", { name: "回复这条车次" }).first().click();
  const replyBar = page.locator('[aria-label="正在回复的工具结果"]');
  await replyBar.waitFor();
  check(
    (await replyBar.innerText()).includes("G9504") && (await replyBar.innerText()).includes("12306"),
    "Reply quote bar must reference the 12306 G9504 card",
  );

  await page.getByRole("textbox", { name: "输入旅行需求" }).fill("返程改到上海虹桥，预算还是 ¥800");
  await page.getByRole("button", { name: "工具与@" }).click();
  await page.locator('[aria-label="快捷工具与提及"]').getByRole("button", { name: "@本地模型" }).click();
  await page.getByRole("button", { name: "发送消息" }).click();

  await page.waitForFunction(() => document.querySelectorAll(".dock-updating-banner").length > 0);
  check((await activityTab.getAttribute("aria-selected")) === "true", "Follow-up run must switch sidebar back to 谁在工作");
  check(createdPayloads.length === 2, "Turn 2 must submit POST /api/runs with reply_to");
  check(createdPayloads[1]?.reply_to?.call_id === "rail_call_1", "Turn 2 reply_to.call_id must preserve rail_call_1");
  check(createdPayloads[1]?.reply_to?.persona === "12306", "Turn 2 reply_to.persona must preserve 12306");

  await dock.locator(".dock-updating-banner").getByText(/重新查询中：返程车次/).waitFor();
  await page.locator('[aria-label="多方协作群聊"]').getByText("先查到上海虹桥的返程，再确认平江路回站路线。").waitFor();
  await spotlight.locator(".spotlight-thinking-preview").getByText("先查到上海虹桥的返程，再确认平江路回站路线。").waitFor();

  // Mid-run composer keeps exactly 1 Stop button alongside "插话发送".
  check((await page.getByRole("button", { name: "停止规划" }).count()) === 1, "Exactly one Stop button must exist during active run");
  const steerButton = page.getByRole("button", { name: "插话发送" });
  await steerButton.waitFor();

  // Turn 3: steer mid-run without stopping first; completion auto-switches back to "当前行程".
  await page.getByRole("textbox", { name: "输入旅行需求" }).fill("@本地模型 优先20:30前后从苏州站发车到上海虹桥");
  await steerButton.click();

  const diffCard = page.locator('section[aria-label="校验器改动摘要"]');
  await diffCard.waitFor();
  await diffCard.locator(".validator-diff-budget").getByText(/¥700\s*→\s*¥680/).waitFor();
  check(steerCount === 1, "Mid-run send must invoke POST /api/runs/{id}/steer");

  check((await itineraryTab.getAttribute("aria-selected")) === "true", "Completed steered run must auto-switch to 当前行程 tab");
  check(
    (await page.locator('section.chat-round[data-latest="false"] .trace-reasoning-toggle').first().getAttribute("aria-expanded")) === "false",
    "Older reasoning rounds must auto-collapse when a newer round becomes latest",
  );
  check(
    (await page.locator('section.chat-round[data-latest="true"] .trace-reasoning-toggle').getAttribute("aria-expanded")) === "true",
    "Newest steered round reasoning must stay expanded",
  );

  check((await page.locator("article.group-tool-card.is-historical .history-tag").count()) >= 1, "Historical tool cards keep 历史消息 tag");
  await dock.getByText("¥680").first().waitFor();
  await dock.getByText(/上海虹桥/).first().waitFor();
  check((await page.locator(".dock-updating-banner").count()) === 0, "Pending dock banner must clear after Turn 3 submits");
  check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "No desktop horizontal overflow");
  check(errors.length === 0, errors.join("; "));

  await page.screenshot({ path: `${outDir}/group-chat-steering.png`, fullPage: true });
  return { passed: true, browser: "Edge", turns: 3, steers: steerCount };
}
