import assert from "node:assert/strict";
import { test } from "node:test";
import { projectEvent } from "./api.ts";
import { humanizeProgressLabel, toolDisplayLabel, toolSpeakerPersona } from "./toolLabel.ts";
import {
  adoptPromptForCard,
  adoptPromptForCardItems,
  adoptPromptForHighlight,
  buildRoundFeed,
  computeClientCardProximity,
  computeItineraryDiffClient,
  deriveActiveWorker,
  deriveBotRoster,
  deriveGuideHighlights,
  detectRednoteShareText,
  formatBatchReplyQuote,
  formatReplyQuote,
  groupIntoRounds,
  inferPendingSectionsClient,
  isDirectToolQuery,
  parseMentionTokens,
  resolveToolProvenance,
  selectLeadToolResult,
} from "./groupChat.ts";
import { normalizeAgentItinerary } from "./normalize.ts";

test("toolSpeakerPersona assigns group-chat personas while keeping toolDisplayLabel stable", () => {
  assert.equal(toolSpeakerPersona("rail__get-tickets").name, "12306");
  assert.equal(toolSpeakerPersona("data__amap_route").name, "高德地图");
  assert.equal(toolSpeakerPersona("rednote__search_notes").name, "小红书");
  assert.equal(toolSpeakerPersona("data__diandian_ask").name, "点点");
  assert.equal(toolSpeakerPersona("open_meteo__weather_forecast").name, "气象");
  assert.equal(toolSpeakerPersona("local__validate_itinerary").name, "校验器");
  assert.equal(toolDisplayLabel("rail__get-tickets"), "查询铁路班次");
});

test("projectEvent maps group-chat reasoning, tool cards, provenance and diff events", () => {
  const toolEvent = projectEvent({
    event: "tool_result",
    run_id: "r1",
    call_id: "research_111111111111",
    name: "rail__get-tickets",
    ok: true,
    tool_card: {
      card_type: "rail",
      persona: "12306",
      headline: "共 2 趟可选车次",
      total_count: 2,
      replyable: true,
      items: [{
        id: "t0",
        title: "G9504",
        subtitle: "苏州南 20:55 至 上海松江 21:10",
        meta: "00:15 · 二等座",
        price: "¥45/人",
        train_code: "G9504",
      }],
    },
  });
  assert.equal(toolEvent.runId, "r1");
  assert.equal(toolEvent.toolCard?.persona, "12306");
  assert.equal(toolEvent.toolCard?.items?.[0]?.trainCode, "G9504");

  const validation = projectEvent({
    event: "output_validated",
    evidence_status: "passed",
    experience_status: "complete",
    adopted_call_ids: ["research_111111111111"],
    validated_call_ids: ["research_111111111111"],
    adopted_trains: [{ train_code: "G9504", from_name: "苏州南站", to_name: "上海松江站", evidence_id: "research_111111111111" }],
  });
  const provenance = resolveToolProvenance(toolEvent, validation);
  assert.deepEqual(provenance, { returned: true, adopted: true, validated: true, adoptedTrainCodes: ["G9504"] });
});

test("groupIntoRounds marks only latest round expanded and parses mentions/reply quotes", () => {
  const quote = formatReplyQuote({
    cardType: "rail",
    persona: "12306",
    headline: "G9504",
    items: [],
  }, {
    id: "t0",
    title: "G9504",
    subtitle: "苏州南 20:55 至 上海松江 21:10",
    seat: "二等座",
    price: "¥45/人",
  }, { callId: "c1", tool: "rail__get-tickets" });
  assert.equal(quote.summary, "12306 · G9504，苏州南 20:55 至 上海松江 21:10，二等座 ¥45/人");

  const mentions = parseMentionTokens("请 @本地模型 再让 @12306 重查");
  assert.equal(mentions.filter((m) => m.mention).length, 2);

  const rounds = groupIntoRounds(
    [
      { id: "u1", role: "user", content: "去苏州1天", createdAt: "10:00", runId: "r1" },
      { id: "a1", role: "assistant", content: "第1版行程", createdAt: "10:01", runId: "r1" },
      { id: "u2", role: "user", content: "@本地模型 返程改到上海虹桥", createdAt: "10:02", runId: "r2", replyTo: quote },
    ],
    [
      { id: "e1", kind: "llm_reasoning", label: "推理", status: "success", timestamp: "10:00", text: "turn1 thinking", runId: "r1" },
      { id: "e2", kind: "llm_reasoning", label: "推理", status: "success", timestamp: "10:02", text: "turn2 thinking", runId: "r2" },
    ],
  );
  assert.equal(rounds.length, 2);
  assert.equal(rounds[0].isLatest, false);
  assert.equal(rounds[1].isLatest, true);
  assert.equal(rounds[0].events[0].text, "turn1 thinking");
  assert.equal(rounds[1].events[0].text, "turn2 thinking");

  const pending = inferPendingSectionsClient("返程改到上海虹桥，预算还是¥800", quote);
  assert.deepEqual(pending.sections, ["return_rail", "transfer", "budget"]);

  const prev = normalizeAgentItinerary({
    request_summary: { destination: "苏州" },
    days: [],
    transport: [{ mode: "高速动车", from_name: "苏州南站", to_name: "上海松江站", fare_cny: 45 }],
    budget_estimate: { total_cny: 500, breakdown: [] },
  });
  const next = normalizeAgentItinerary({
    request_summary: { destination: "苏州" },
    days: [],
    transport: [{ mode: "高速动车", from_name: "苏州站", to_name: "上海虹桥站", fare_cny: 39.5 }],
    budget_estimate: { total_cny: 494.5, breakdown: [] },
  });
  const diff = computeItineraryDiffClient(prev, next);
  assert.ok(diff && diff.changedSections.includes("return_rail") && diff.changedSections.includes("budget"));
});

test("humanizeProgressLabel hides raw tool ids while preserving user-facing labels", () => {
  assert.equal(humanizeProgressLabel("正在调用工具: data__diandian_ask", "data__diandian_ask"), "点点 · 向点点了解攻略");
  assert.equal(humanizeProgressLabel("正在处理工具结果: rail__get-tickets", "rail__get-tickets"), "12306 · 已返回结果");
  assert.equal(humanizeProgressLabel("正在核验地图地点"), "正在核验地图地点");
});

test("buildRoundFeed coalesces consecutive same-Bot queries and derives active worker + roster", () => {
  const railCall1 = projectEvent({
    event: "tool_call",
    call_id: "c_rail_1",
    name: "rail__get-tickets",
    target_persona: "12306",
    call_summary: "查去程车次",
  });
  const railRes1 = projectEvent({
    event: "tool_result",
    call_id: "c_rail_1",
    name: "rail__get-tickets",
    ok: true,
    latency_ms: 450,
    tool_card: {
      card_type: "rail",
      persona: "12306",
      headline: "G7006 上海虹桥→苏州站",
      replyable: true,
      items: [{ id: "g7006", title: "G7006", train_code: "G7006", subtitle: "08:15-08:43" }],
    },
  });
  const railCall2 = projectEvent({
    event: "tool_call",
    call_id: "c_rail_2",
    name: "rail__get-tickets",
    target_persona: "12306",
    call_summary: "查返程车次",
  });
  const railRes2 = projectEvent({
    event: "tool_result",
    call_id: "c_rail_2",
    name: "rail__get-tickets",
    ok: true,
    latency_ms: 520,
    tool_card: {
      card_type: "rail",
      persona: "12306",
      headline: "G9504 苏州南→上海松江",
      replyable: true,
      items: [{ id: "g9504", title: "G9504", train_code: "G9504", subtitle: "20:55-21:10" }],
    },
  });
  const diandianCall = projectEvent({
    event: "tool_call",
    call_id: "c_dd",
    name: "data__diandian_ask",
    target_persona: "点点",
    call_summary: "检索平江路与地道美食攻略",
  });
  const validation = projectEvent({
    event: "output_validated",
    adopted_call_ids: ["c_rail_1"],
    validated_call_ids: ["c_rail_1"],
  });

  const feed = buildRoundFeed([railCall1, railRes1, railCall2, railRes2, diandianCall]);
  assert.equal(feed.filter((item) => item.kind === "tool_group").length, 1);
  const railGroup = feed.find((item) => item.kind === "tool_group");
  assert.equal(railGroup.events.length, 2);
  assert.equal(selectLeadToolResult(railGroup.events, validation).callId, "c_rail_1");

  const active = deriveActiveWorker({
    events: [railCall1, railRes1, railCall2, railRes2, diandianCall],
    runProgress: projectEvent({
      event: "run_progress",
      phase: "tool_call",
      label: "正在调用工具: data__diandian_ask",
      active_tool: "data__diandian_ask",
      status: "running",
      elapsed_ms: 52700,
    }),
    streamingThinking: "",
    streamingAnswer: "",
    isSending: true,
    elapsedMs: 52700,
  });
  assert.equal(active?.persona, "点点");
  assert.equal(active?.task, "检索平江路与地道美食攻略");

  const roster = deriveBotRoster([railCall1, railRes1, railCall2, railRes2, diandianCall], active, true);
  assert.equal(roster.find((row) => row.name === "点点")?.status, "working");
  assert.equal(roster.find((row) => row.name === "12306")?.status, "done");
  assert.equal(roster.find((row) => row.name === "12306")?.callsCount, 2);
  assert.equal(roster.find((row) => row.name === "小红书")?.status, "idle");
});

test("buildRoundFeed drops bare steer_received, coalesces agent_progress, and strips @mentions in titles", async () => {
  const { travelSessionTitle } = await import("./ui.ts");
  assert.equal(travelSessionTitle("@本地模型 不用查评弹了，保持原路线", ""), "不用查评弹了，保持原路线");

  const bareSteer = projectEvent({ event: "steer_received", run_id: "r2", query: "@本地模型 改到上海站", ts: "10:00" });
  const ackOpt = {
    id: "steer-ack-1",
    kind: "agent_progress",
    label: "Agent · 进度",
    detail: "已收到新要求：返程车次重新查询中",
    status: "running",
    timestamp: "10:00",
  };
  const ackBackend = projectEvent({
    event: "agent_progress",
    run_id: "r2",
    label: "已按新要求接管规划",
    detail: "已按新要求接管规划：仅重查返程车次",
    status: "running",
    timestamp: "10:01",
  });
  const feed = buildRoundFeed([bareSteer, ackOpt, ackBackend]);
  assert.equal(feed.filter((item) => item.kind === "agent_progress").length, 1);
  assert.equal(feed[0].event.detail, "已按新要求接管规划：仅重查返程车次");
});

test("isDirectToolQuery, adoptPromptForCard, and skipped Bot roster status work together", () => {
  assert.equal(isDirectToolQuery("@12306 查明晚 20:00 后苏州到上海虹桥的二等座"), true);
  assert.equal(isDirectToolQuery("出发地：上海市\n\n@高德 平江路打车到苏州站要多久"), true);
  assert.equal(isDirectToolQuery("当前默认出发地为上海市。@高德 平江路打车到苏州站要多久"), true);
  assert.equal(isDirectToolQuery("@小红书 平江路评弹茶馆"), true);
  assert.equal(isDirectToolQuery("@气象 周六苏州下雨吗"), true);
  assert.equal(isDirectToolQuery("@本地模型 返程改到上海虹桥"), false);
  assert.equal(isDirectToolQuery("@12306 @高德 同时查一下"), false);
  assert.equal(isDirectToolQuery("@12306 "), false);
  assert.equal(isDirectToolQuery("@12306 采用到行程"), false);

  const railPrompt = adoptPromptForCard(
    { cardType: "rail", persona: "12306", headline: "G7016", items: [] },
    { id: "t1", title: "G7016" },
  );
  assert.equal(railPrompt, "@本地模型 改用这班车次（G7016）更新行程");
  assert.equal(
    adoptPromptForCard({ cardType: "rednote", persona: "小红书", headline: "笔记", items: [] }, { id: "n1", title: "平江路茶馆" }),
    "@本地模型 采用这条攻略笔记「平江路茶馆」加入行程",
  );
  assert.equal(
    adoptPromptForCard({ cardType: "route", persona: "高德地图", headline: "步行路线", items: [] }),
    "@本地模型 采用此结果更新行程",
  );

  const skippedEvent = projectEvent({
    event: "tool_result",
    call_id: "c_dd_timeout",
    name: "data__diandian_ask",
    ok: false,
    error_code: "RESEARCH_TIMEOUT",
    detail: "RESEARCH_TIMEOUT",
    tool_card: { card_type: "diandian", persona: "点点", headline: "点点查询超时", items: [] },
  });
  const roster = deriveBotRoster([skippedEvent], null, false);
  assert.equal(roster.find((row) => row.name === "点点")?.status, "skipped");
});

test("background enrichment worker, diandian adopt prompt, and sidebar title formatting work", async () => {
  const { formatSessionListTitle, filterSessions } = await import("./ui.ts");
  assert.equal(
    adoptPromptForCard({ cardType: "diandian", persona: "点点", headline: "当地攻略", items: [] }),
    "@本地模型 参考点点这条当地攻略优化行程",
  );
  const bgState = {
    status: "running",
    active_persona: "点点",
    active_tool: "data__diandian_ask",
    label: "点点正在后台整理当地玩法与避坑攻略",
    elapsed_ms: 4200,
  };
  const bgWorker = deriveActiveWorker({
    events: [],
    runProgress: null,
    streamingThinking: "",
    streamingAnswer: "",
    isSending: false,
    elapsedMs: 0,
    backgroundEnrichment: bgState,
  });
  assert.equal(bgWorker?.persona, "点点");
  assert.equal(bgWorker?.isBackground, true);
  assert.equal(bgWorker?.elapsedMs, 4200);
  const bgRoster = deriveBotRoster([], bgWorker, false, bgState);
  assert.equal(bgRoster.find((row) => row.name === "点点")?.status, "working");

  assert.equal(
    formatSessionListTitle({ session_id: "s1", title: "2026-11-26，上海出发去苏州...", destination: "苏州", days: 1 }),
    "苏州 · 1 天",
  );
  assert.equal(
    formatSessionListTitle({ session_id: "s2", title: "@本地模型 苏州两日" }, "苏州两日"),
    "苏州两日",
  );
  assert.equal(
    filterSessions([{ session_id: "s1", title: "2026-11-26", destination: "苏州" }], "苏州").length,
    1,
  );
});

test("guide highlights extraction, adopt prompt, and bg_error recovery deduplication work", () => {
  const errEv = projectEvent({
    event: "tool_result",
    run_id: "r1",
    call_id: "bg_err_rn",
    name: "rednote__search_notes",
    ok: false,
    error_code: "RESEARCH_TIMEOUT",
    detail: "小红书超时",
    mode: "background_enrichment",
  });
  const feedWithErr = buildRoundFeed([errEv]);
  const errItem = feedWithErr.find((it) => it.kind === "bg_error");
  assert.equal(errItem?.persona, "小红书");

  const okEv = projectEvent({
    event: "tool_result",
    run_id: "r1",
    call_id: "bg_ok_rn",
    name: "rednote__search_notes",
    ok: true,
    mode: "background_enrichment",
    tool_card: {
      card_type: "rednote",
      persona: "小红书",
      headline: "平江路评弹茶馆推荐",
      replyable: true,
      items: [{ id: "n1", title: "平江路评弹茶馆" }],
    },
    guide_highlights: [
      {
        id: "hl-1",
        call_id: "bg_ok_rn",
        persona: "小红书",
        category: "food",
        title: "平江路评弹茶馆",
        summary: "边听评弹边吃苏式点心",
        adoptable: true,
        adopt_label: "平江路评弹茶馆",
      },
    ],
  });
  const feedRecovered = buildRoundFeed([errEv, okEv]);
  assert.equal(feedRecovered.some((it) => it.kind === "bg_error"), false);
  assert.equal(feedRecovered.filter((it) => it.kind === "tool_group").length, 1);

  const highlights = deriveGuideHighlights([okEv]);
  assert.equal(highlights.length, 1);
  assert.equal(highlights[0].title, "平江路评弹茶馆");
  assert.equal(adoptPromptForHighlight(highlights[0]), "@本地模型 把「平江路评弹茶馆」加入行程");

  const fallbackEv = projectEvent({
    event: "tool_result",
    run_id: "r2",
    call_id: "c_rn_fb",
    name: "rednote__search_notes",
    ok: true,
    tool_card: {
      card_type: "rednote",
      persona: "小红书",
      headline: "苏州园林避坑",
      replyable: true,
      items: [{ id: "n2", title: "留园早间游览", subtitle: "提前线上预约门票", detail: "建议8点前入园并预约讲解。" }],
    },
  });
  const fbHighlights = deriveGuideHighlights([fallbackEv]);
  assert.equal(fbHighlights.length, 1);
  assert.equal(fbHighlights[0].category, "booking");
  assert.equal(fallbackEv.toolCard?.items?.[0]?.detail, "建议8点前入园并预约讲解。");

  const rnBatchCard = {
    cardType: "rednote",
    persona: "小红书",
    headline: "澳门美食攻略",
    items: [
      { id: "n1", title: "官也街猪扒包" },
      { id: "n2", title: "龙环葡韵散步线" },
    ],
  };
  const batchPrompt = adoptPromptForCardItems(rnBatchCard, rnBatchCard.items);
  assert.match(batchPrompt, /批量参考以下 2 篇小红书攻略笔记.*「官也街猪扒包」、「龙环葡韵散步线」/);
  const batchQuote = formatBatchReplyQuote(rnBatchCard, rnBatchCard.items, { callId: "rn1" });
  assert.equal(batchQuote.summary, "小红书 · 已选 2 项：官也街猪扒包、龙环葡韵散步线");
  assert.equal(
    adoptPromptForCard(
      { cardType: "diandian", persona: "点点", headline: "建议", items: [] },
      { id: "d1", title: "半岛老城上午路线" },
    ),
    "@本地模型 参考点点这条建议「半岛老城上午路线」优化行程",
  );
});

test("P1 proximity badge, Rednote paste detection, and mediation card normalization", () => {
  assert.equal(detectRednoteShareText("复制本条信息，打开【小红书】查看 http://xhslink.com/a/123"), true);
  assert.equal(detectRednoteShareText("今天想去西湖逛一逛"), false);

  const itinerary = {
    days: [
      {
        items: [
          { title: "拙政园", kind: "attraction", geo: { latitude: 31.3239, longitude: 120.6295 } },
        ],
      },
    ],
    mapPlaces: [
      { id: "p1", name: "平江路", geo: { latitude: 31.3189, longitude: 120.6311 } },
      { id: "p2", name: "金鸡湖", geo: { latitude: 31.3125, longitude: 120.696 } },
    ],
  };

  const onRoute = computeClientCardProximity({ title: "平江路特色生煎" }, itinerary);
  assert.equal(onRoute?.tier, "on_route");
  assert.match(onRoute?.label ?? "", /顺路/);

  const detour = computeClientCardProximity({ title: "金鸡湖音乐喷泉" }, itinerary);
  assert.equal(detour?.tier, "detour");
  assert.match(detour?.label ?? "", /偏离主线/);

  const ev = projectEvent({
    id: "ev-med-1",
    event: "tool_result",
    name: "local__mediate_group",
    ok: true,
    tool_card: {
      card_type: "mediation",
      persona: "同行协调",
      headline: "已协调 2 类同行诉求",
      replyable: true,
      items: [
        {
          id: "m1",
          title: "全员同行段",
          subtitle: "上午共游拙政园",
          proximity: {
            day_index: 0,
            anchor_name: "拙政园",
            distance_m: 320,
            tier: "on_route",
            label: "距 Day 1 拙政园 320m · 顺路",
          },
        },
      ],
      mediation: {
        headline: "已协调 2 类同行诉求",
        members: [{ role: "老人", summary: "少走路", hard_constraints: ["控步数"] }],
        conflicts: ["作息差异"],
        shared_blocks: [{ slot: "09:00-12:00", title: "全员同行段 · 核心景点", detail: "平缓游览" }],
        split_blocks: [
          {
            slot: "14:00-17:00",
            title: "分头活动段 · 午后分流",
            groups: [{ members: "老人组", plan: "回酒店休息" }],
            rejoin_note: "18:00 汇合",
          },
        ],
        planning_prompt: "@本地模型 按折中方案规划",
      },
    },
  });
  assert.ok(ev.toolCard);
  assert.equal(ev.toolCard.cardType, "mediation");
  assert.equal(ev.toolCard.mediation?.planningPrompt, "@本地模型 按折中方案规划");
  assert.equal(ev.toolCard.items?.[0]?.proximity?.tier, "on_route");
  assert.equal(adoptPromptForCard(ev.toolCard), "@本地模型 按折中方案规划");
  assert.equal(toolSpeakerPersona("local__mediate_group").name, "同行协调");
});

test("guide search persona, @攻略 direct mention normalization, and guide card adopt prompts", () => {
  assert.equal(toolSpeakerPersona("data__guide_search").name, "攻略搜索");
  assert.equal(toolDisplayLabel("data__amap_poi_search"), "检索城市景点地标");
  assert.equal(toolDisplayLabel("data__guide_search"), "搜索公开旅游攻略");
  assert.equal(isDirectToolQuery("@攻略 成都三日游攻略"), true);
  assert.equal(isDirectToolQuery("@攻略搜索 成都三日游攻略"), true);
  assert.equal(parseMentionTokens("请 @攻略 查成都").filter((m) => m.mention).length, 1);

  const guideCard = {
    cardType: "guide",
    persona: "攻略搜索",
    headline: "成都公开攻略",
    items: [
      { id: "g1", title: "大熊猫基地", subtitle: "建议早上入园" },
      { id: "g2", title: "宽窄巷子", subtitle: "下午慢逛茶馆" },
    ],
  };
  assert.equal(
    adoptPromptForCard(guideCard, guideCard.items[0]),
    "@本地模型 参考这条公开攻略「大熊猫基地」加入行程",
  );
  assert.match(
    adoptPromptForCardItems(guideCard, guideCard.items),
    /批量参考以下 2 条公开攻略/,
  );

  assert.equal(toolSpeakerPersona("data__flyai_flights").name, "飞猪旅行");
  assert.equal(toolDisplayLabel("data__flyai_hotels"), "飞猪实时查酒店");
  assert.equal(isDirectToolQuery("@飞猪 上海到成都机票"), true);
  assert.equal(isDirectToolQuery("@飞猪旅行 成都宽窄巷子酒店"), true);
  assert.equal(parseMentionTokens("让 @飞猪 查酒店").filter((m) => m.mention).length, 1);
  assert.match(
    adoptPromptForCard({ cardType: "hotel", persona: "飞猪旅行", headline: "成都酒店", items: [] }, { id: "h1", title: "测试酒店" }),
    /住宿选用「测试酒店」/,
  );
});
