import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..", "..");
const webRoot = path.join(repoRoot, "web");
const defaultOutDir = path.join(repoRoot, "output", "live-smoke");

const require = createRequire(path.join(webRoot, "package.json"));
const { chromium } = require("playwright");

function parseArgs(argv) {
  let outputDir = process.env.LIVE_SMOKE_OUTPUT_DIR || defaultOutDir;
  const flags = new Set();
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--output-dir" && i + 1 < argv.length) {
      outputDir = path.resolve(argv[i + 1]);
      i += 1;
      continue;
    }
    if (arg.startsWith("--output-dir=")) {
      outputDir = path.resolve(arg.slice("--output-dir=".length));
      continue;
    }
    flags.add(arg);
  }
  return {
    selfCheck: flags.has("--self-check") || process.env.LIVE_SMOKE_SELF_CHECK === "1",
    outputDir,
    apiTarget: process.env.VITE_API_TARGET || "http://127.0.0.1:8000",
    modelProfile: process.env.LIVE_SMOKE_MODEL_PROFILE || "",
    timeoutMs: Math.max(30_000, Number.parseInt(process.env.LIVE_SMOKE_TIMEOUT_MS || "180000", 10) || 180_000),
  };
}

async function launchBrowser() {
  const base = { headless: true, args: ["--no-proxy-server"] };
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    return chromium.launch({ ...base, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
  }
  if (process.env.PLAYWRIGHT_CHANNEL) {
    return chromium.launch({ ...base, channel: process.env.PLAYWRIGHT_CHANNEL });
  }
  try {
    return await chromium.launch(base);
  } catch {
    return chromium.launch({ ...base, channel: "msedge" });
  }
}

function futureIsoDate(daysAhead) {
  const dt = new Date(Date.now() + daysAhead * 86_400_000);
  return dt.toISOString().slice(0, 10);
}

async function setupSelfCheckMocks(page, travelDay) {
  const sessionId = "smoke-session-1";
  const baseItinerary = {
    answer: "概览：苏州一日行程已生成（拙政园 + 平江路 + G550/G2193 二等座）。",
    request_summary: {
      origin: "上海",
      destination: "苏州",
      start_date: travelDay,
      end_date: travelDay,
      travelers: 1,
      budget_cny: 800,
    },
    transport: [
      {
        mode: "rail",
        from_name: "上海虹桥站",
        to_name: "苏州北站",
        day_index: 0,
        duration_min: 23,
        fare_cny: 40,
        departure_window: "07:22-07:45",
        summary: `G550次，${travelDay}，07:22-07:45，二等座 ¥40`,
        source: { kind: "tool", tool: "rail__get-tickets", evidence_id: "rail_out" },
      },
      {
        mode: "rail",
        from_name: "苏州北站",
        to_name: "上海虹桥站",
        day_index: 0,
        duration_min: 23,
        fare_cny: 40,
        departure_window: "18:52-19:15",
        summary: `G2193次，${travelDay}，18:52-19:15，二等座 ¥40`,
        source: { kind: "tool", tool: "rail__get-tickets", evidence_id: "rail_ret" },
      },
    ],
    days: [
      {
        date: travelDay,
        items: [
          { title: "拙政园", kind: "attraction", time_slot: "09:00-11:30", duration_min: 150, source: { kind: "inference" } },
          { title: "午餐（就近自选）", kind: "meal", time_slot: "12:00-13:00", duration_min: 60, source: { kind: "inference" } },
          { title: "平江路", kind: "attraction", time_slot: "13:30-16:30", duration_min: 180, source: { kind: "inference" } },
        ],
      },
    ],
    budget_estimate: {
      total_cny: 340,
      breakdown: [
        { item: "往返高铁二等座", amount_cny: 80 },
        { item: "门票与餐饮估算", amount_cny: 260 },
      ],
    },
    unconfirmed: [],
  };

  const turn3Itinerary = structuredClone(baseItinerary);
  turn3Itinerary.answer = "概览：已将拙政园顺延至 09:00-12:00（180 分钟），返程 G2193 保持不变。";
  turn3Itinerary.days[0].items[0] = { ...turn3Itinerary.days[0].items[0], time_slot: "09:00-12:00", duration_min: 180 };
  turn3Itinerary.days[0].items[1] = { ...turn3Itinerary.days[0].items[1], time_slot: "12:15-13:15", duration_min: 60 };

  const runs = [];
  let timelineCalls = 0;

  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    const pathname = url.pathname;
    const method = route.request().method();
    const json = (body, status = 200) =>
      route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });

    if (pathname === "/api/models") {
      return json({ default_profile: "ollama-qwen3.5-4b", models: [{ id: "ollama-qwen3.5-4b", label: "Qwen3.5 4B · 本地 64K", configured: true }] });
    }
    if (pathname === "/api/capabilities") {
      return json({ checked_at: "2026-11-21T10:00:00Z", modules: [] });
    }
    if (pathname === "/api/sessions") {
      const latest = runs.at(-1);
      return json({
        sessions: latest
          ? [{
              session_id: sessionId,
              title: "苏州 · 1 天",
              latest_run_id: latest.run_id,
              latest_status: "submitted",
              turn_count: runs.length,
              updated_at: "2026-11-21T10:02:00Z",
            }]
          : [],
      });
    }
    if (pathname === "/api/runs" && method === "GET") {
      return json({ runs: [] });
    }
    if (pathname === "/api/runs" && method === "POST") {
      const payload = route.request().postDataJSON();
      const idx = runs.length + 1;
      const runId = `smoke-run-${idx}`;
      const query = String(payload?.query || "");
      const isDirectRail = query.includes("@12306");
      const isTimeShift = query.includes("多玩半小时");

      let events;
      let itinerary = isTimeShift ? turn3Itinerary : baseItinerary;
      let answer = isTimeShift
        ? turn3Itinerary.answer
        : isDirectRail
          ? "12306 直连查询结果：为您查到苏州站 → 上海虹桥 G7016（20:30-21:01，二等座 ¥40/人）。"
          : baseItinerary.answer;

      if (isDirectRail) {
        events = [
          { event: "run_start", run_id: runId, mode: "direct_tool", ts: "2026-11-21T10:01:00Z" },
          {
            event: "tool_result",
            run_id: runId,
            call_id: "direct_rail_smoke",
            name: "rail__get-tickets",
            ok: true,
            tool_card: {
              card_type: "rail",
              persona: "12306",
              headline: "苏州站 → 上海虹桥站（直连查询）",
              items: [{ title: "G7016 20:30-21:01 二等座 ¥40/人", detail: "有余票", train_code: "G7016", from_station: "苏州站", to_station: "上海虹桥", price: "¥40" }],
            },
            ts: "2026-11-21T10:01:01Z",
          },
          { event: "run_end", run_id: runId, status: "submitted", mode: "direct_tool", ts: "2026-11-21T10:01:02Z" },
        ];
      } else if (isTimeShift) {
        events = [
          { event: "run_start", run_id: runId, mode: "partial_patch", ts: "2026-11-21T10:02:00Z" },
          {
            event: "itinerary_diff",
            run_id: runId,
            diff: {
              headline: "已核验并更新当前行程（日程时段）",
              changed_sections: ["days"],
              items: [{ section: "days", label: "日程时段", detail: "时段调整：拙政园 09:00-11:30 → 09:00-12:00" }],
            },
            ts: "2026-11-21T10:02:01Z",
          },
          { event: "output_validated", run_id: runId, schema_ok: true, assessment: { evidence: "passed", experience: "complete" }, ts: "2026-11-21T10:02:02Z" },
          { event: "run_end", run_id: runId, status: "submitted", mode: "partial_patch", ts: "2026-11-21T10:02:02Z" },
        ];
      } else {
        events = [
          { event: "run_start", run_id: runId, model: "Qwen3.5 4B · 本地 64K", ts: "2026-11-21T10:00:00Z" },
          { event: "output_validated", run_id: runId, schema_ok: true, assessment: { evidence: "passed", experience: "complete" }, ts: "2026-11-21T10:00:02Z" },
          { event: "run_end", run_id: runId, status: "submitted", ts: "2026-11-21T10:00:02Z" },
        ];
      }

      const record = {
        run_id: runId,
        session_id: sessionId,
        query,
        status: "submitted",
        answer,
        itinerary,
        events,
        messages: [{ role: "user", content: query }, { role: "assistant", content: answer }],
      };
      runs.push(record);
      return json(record, 202);
    }
    const runMatch = pathname.match(/^\/api\/runs\/([^/]+)$/);
    if (runMatch) {
      const rec = runs.find((item) => item.run_id === runMatch[1]);
      return rec ? json(rec) : json({ detail: "not found" }, 404);
    }
    const eventsMatch = pathname.match(/^\/api\/runs\/([^/]+)\/events$/);
    if (eventsMatch) {
      const rec = runs.find((item) => item.run_id === eventsMatch[1]);
      if (!rec) return json({ detail: "not found" }, 404);
      const sse = rec.events.map((ev) => `data: ${JSON.stringify(ev)}\n\n`).join("");
      return route.fulfill({ status: 200, contentType: "text/event-stream", body: sse });
    }
    if (pathname === `/api/sessions/${sessionId}/timeline`) {
      timelineCalls += 1;
      const allEvents = runs.flatMap((r) => r.events);
      const allMessages = runs.flatMap((r) => r.messages);
      const latest = runs.at(-1);
      return json({
        session_id: sessionId,
        title: "苏州 · 1 天旅行计划",
        latest_run_id: latest?.run_id || "",
        itinerary: latest?.itinerary || baseItinerary,
        messages: allMessages,
        events: allEvents,
        runs: runs.map((r) => ({ run_id: r.run_id, query: r.query, status: r.status, answer: r.answer })),
      });
    }
    if (pathname.endsWith("/enrichment/events")) {
      return route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: `data: ${JSON.stringify({ event: "background_enrichment_done" })}\n\n`,
      });
    }
    return json({});
  });

  return { getTimelineCalls: () => timelineCalls };
}

async function waitForRoundComplete(page, expectedRoundCount, timeoutMs) {
  await page.waitForFunction(
    (count) => {
      const rounds = document.querySelectorAll("section.chat-round");
      if (rounds.length < count) return false;
      if (document.querySelectorAll(".stop-button").length > 0) return false;
      const latest = rounds[count - 1];
      return Boolean(latest?.querySelector(".answer-copy, .group-tool-card, .validator-diff-card"));
    },
    expectedRoundCount,
    { timeout: timeoutMs },
  );
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const outDir = opts.outputDir;
  await mkdir(outDir, { recursive: true });

  if (!opts.selfCheck) {
    const res = await fetch(`${opts.apiTarget}/api/health`).catch(() => null);
    if (!res || !res.ok) {
      throw new Error(`Backend not reachable at ${opts.apiTarget}/api/health (pass --self-check for offline fixture mode)`);
    }
  }

  const viteEntry = pathToFileURL(path.join(webRoot, "node_modules", "vite", "dist", "node", "index.js")).href;
  const { createServer } = await import(viteEntry);
  const viteServer = await createServer({
    root: webRoot,
    logLevel: "silent",
    server: {
      host: "127.0.0.1",
      port: 0,
      strictPort: false,
      proxy: opts.selfCheck ? undefined : { "/api": opts.apiTarget },
    },
  });
  await viteServer.listen();
  const baseUrl = `http://127.0.0.1:${viteServer.httpServer.address().port}`;
  const browser = await launchBrowser();

  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 960 }, serviceWorkers: "block" });
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));

    const travelDay = futureIsoDate(2);
    let mockHandle = null;
    if (opts.selfCheck) {
      mockHandle = await setupSelfCheckMocks(page, travelDay);
    }

    let liveTimelineRequests = 0;
    page.on("request", (req) => {
      if (new URL(req.url()).pathname.endsWith("/timeline")) {
        liveTimelineRequests += 1;
      }
    });

    await page.goto(baseUrl, { waitUntil: "networkidle" });

    if (opts.modelProfile && !opts.selfCheck) {
      await page.getByRole("button", { name: "规划设置" }).first().click().catch(async () => {
        await page.locator(".composer-settings").first().click();
      });
      const sel = page.getByRole("combobox", { name: "选择本次使用的模型" });
      if (await sel.count()) {
        await sel.selectOption(opts.modelProfile);
      }
      await page.getByRole("button", { name: "完成设置" }).click();
    }

    const prefix = opts.selfCheck ? "self-check" : "live";
    const tStart = Date.now();

    // Turn 1: Create 1-day Suzhou trip
    const t1 = Date.now();
    await page.getByRole("textbox", { name: "输入旅行需求" }).fill(
      `${travelDay}，上海出发去苏州玩1天，1名成人，预算800元，往返高铁二等座，想去拙政园、平江路。`,
    );
    await page.waitForFunction(() => !document.querySelector(".send-button")?.disabled);
    await page.getByRole("button", { name: "发送消息" }).click();
    await waitForRoundComplete(page, 1, opts.timeoutMs);
    const turn1Ms = Date.now() - t1;
    await page.screenshot({ path: path.join(outDir, `${prefix}-turn1.png`), fullPage: true });

    // Turn 2: Direct @12306 query (non-destructive)
    const t2 = Date.now();
    await page.getByRole("textbox", { name: "输入旅行需求" }).fill("@12306 查苏州站到上海虹桥 19:00 后的高铁二等座");
    await page.waitForFunction(() => !document.querySelector(".send-button")?.disabled);
    await page.getByRole("button", { name: "发送消息" }).click();
    await waitForRoundComplete(page, 2, opts.timeoutMs);
    const turn2Ms = Date.now() - t2;
    await page.screenshot({ path: path.join(outDir, `${prefix}-turn2.png`), fullPage: true });

    // Turn 3: P12 deterministic micro-patch ("拙政园多玩半小时")
    const t3 = Date.now();
    await page.getByRole("textbox", { name: "输入旅行需求" }).fill("@本地模型 拙政园多玩半小时");
    await page.waitForFunction(() => !document.querySelector(".send-button")?.disabled);
    await page.getByRole("button", { name: "发送消息" }).click();
    await waitForRoundComplete(page, 3, opts.timeoutMs);
    const turn3Ms = Date.now() - t3;
    const dock = page.locator('aside[aria-label="当前行程实时看板"]');
    await dock.waitFor();
    if (opts.selfCheck) {
      await page.getByText(/09:00-12:00/).first().waitFor({ timeout: 10_000 });
    }
    await page.screenshot({ path: path.join(outDir, `${prefix}-turn3.png`), fullPage: true });

    // Turn 4: Reload persistence verification via /api/sessions/{id}/timeline
    await page.reload({ waitUntil: "networkidle" });
    await page.waitForFunction(() => document.querySelectorAll("section.chat-round").length >= 3, null, { timeout: 30_000 });
    await dock.waitFor();
    const timelineCalls = mockHandle ? mockHandle.getTimelineCalls() : liveTimelineRequests;
    assert(timelineCalls >= 1, "Reload must call GET /api/sessions/{id}/timeline");
    assert(errors.length === 0, `Unexpected page errors: ${errors.join("; ")}`);

    const summary = {
      passed: true,
      mode: opts.selfCheck ? "self-check" : "live",
      turns: 3,
      turn1_ms: turn1Ms,
      turn2_direct_ms: turn2Ms,
      turn3_micro_patch_ms: turn3Ms,
      total_ms: Date.now() - tStart,
      timeline_calls_on_reload: timelineCalls,
    };
    await writeFile(path.join(outDir, `${prefix}-summary.json`), JSON.stringify(summary, null, 2), "utf8");
    console.log(JSON.stringify(summary));
    await context.close();
  } finally {
    await browser.close();
    await viteServer.close();
  }
}

main().catch((err) => {
  console.error("[live-smoke FAIL]", err);
  process.exit(1);
});
