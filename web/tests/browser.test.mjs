import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { test, before, after } from "node:test";
import { readFile, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { Script } from "node:vm";
import { chromium } from "playwright";
import { createServer, preview } from "vite";

let server;
let browser;
let baseUrl;
const root = fileURLToPath(new URL("../", import.meta.url));
const output = fileURLToPath(new URL("../../output/playwright/contracts/", import.meta.url));
const liveAmap = process.env.AMAP_LIVE_TEST === "1";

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

before(async () => {
  await mkdir(output, { recursive: true });
  const host = liveAmap ? "localhost" : "127.0.0.1";
  server = await createServer({ root, server: { host, port: 0, strictPort: false } });
  await server.listen();
  const address = server.httpServer.address();
  baseUrl = `http://${host}:${address.port}`;
  browser = await launchBrowser();
});

after(async () => {
  await browser?.close();
  await server?.close();
});

for (const name of ["structured-planning", "run-completion", "run-continuity", "retry-context", "session-map", "journey-research", "weather-query", "route-query", "budget-details", "startup-fallback", "project-audit", "desktop-workspace", "run-timeout", "brand-visual", "group-chat-steering", "group-chat-p1-p2", "wave-features", "runtime-settings", ...(liveAmap ? ["real-map"] : [])]) {
  test(name, { timeout: 120_000 }, async () => {
    const context = await browser.newContext({ viewport: { width: 1440, height: 960 }, serviceWorkers: "block", ignoreHTTPSErrors: liveAmap });
    await context.route("**/*", (route) => {
      const url = new URL(route.request().url());
      const trustedMapHost = liveAmap && (url.hostname.endsWith(".amap.com") || url.hostname === "amap.com" || url.hostname.endsWith(".autonavi.com"));
      return url.origin === baseUrl || trustedMapHost ? route.continue() : route.abort("blockedbyclient");
    });
    const page = await context.newPage();
    await context.tracing.start({ screenshots: true, snapshots: true });
    try {
      let source = await readFile(new URL(`./${name}.browser.cjs`, import.meta.url), "utf8");
      source = source.replaceAll("http://127.0.0.1:5173", baseUrl)
        .replaceAll("output/playwright/contracts/", `${output.replaceAll("\\", "/")}/`)
        .replaceAll(/output\/(?:run-completion|retry-context|run-timeout)-20261012\//g, `${output.replaceAll("\\", "/")}/`);
      // These callbacks are trusted, checked-in test fixtures, never user input.
      const run = new Script(`(${source.trim()})`, { filename: `${name}.browser.cjs` }).runInThisContext();
      const evidence = name === "real-map"
        ? JSON.parse(await readFile(new URL("./fixtures/amap-itinerary.json", import.meta.url), "utf8"))
        : undefined;
      const result = await run(page, evidence);
      assert.equal(result.passed, true);
    } catch (error) {
      await page.screenshot({ path: `${output}/${name}-failure.png`, fullPage: true }).catch(() => {});
      await context.tracing.stop({ path: `${output}/${name}-failure.zip` }).catch(() => {});
      throw error;
    } finally {
      await context.close();
    }
  });
}

test("offline-shell", { timeout: 120_000 }, async () => {
  const outDir = await mkdtemp(join(tmpdir(), "travel-agent-offline-shell-"));
  const context = await browser.newContext({ serviceWorkers: "allow", viewport: { width: 1440, height: 960 } });
  let staticServer;
  const browserErrors = [];
  context.on("page", (page) => {
    page.on("pageerror", (error) => browserErrors.push(error.message));
    page.on("requestfailed", (request) => {
      const path = new URL(request.url()).pathname;
      if (path.startsWith("/assets/")) browserErrors.push(`${path} ${request.failure()?.errorText}`);
    });
  });
  try {
    // Vite's development server sets NODE_ENV in this process.
    await promisify(execFile)(process.execPath, ["node_modules/vite/bin/vite.js", "build", "--outDir", outDir], {
      cwd: root,
      env: { ...process.env, NODE_ENV: "production" },
    });
    staticServer = await preview({ root, build: { outDir }, preview: { host: "127.0.0.1", port: 0 } });
    const origin = `http://127.0.0.1:${staticServer.httpServer.address().port}`;
    const runId = "offline-fixture";
    const tripTitle = "已缓存的杭州行程";
    const itinerary = {
      custom_title: tripTitle,
      request_summary: { destination: "杭州" },
      days: [{ date: "2026-11-01", items: [{ time_slot: "09:00-10:00", title: "西湖步行" }] }],
    };
    let hadRemoteWrite = false;
    await context.route(`${origin}/api/**`, (route) => {
      const request = route.request();
      const path = new URL(request.url()).pathname;
      const json = (body) => route.fulfill({ json: body });
      if (request.method() !== "GET") hadRemoteWrite = true;
      if (path === "/api/health") return json({ registry: {} });
      if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", configured: true, label: "合成模型" }] });
      if (path === "/api/sessions") return json({ sessions: [{ session_id: runId, title: tripTitle, latest_run_id: runId }] });
      if (path === `/api/sessions/${runId}/timeline`) return json({
        session_id: runId, title: tripTitle, latest_run_id: runId, itinerary_run_id: runId,
        latest_status: "submitted", itinerary, runs: [{ run_id: runId, has_itinerary: true, status: "submitted", query: tripTitle }],
        messages: [{ run_id: runId, role: "user", content: tripTitle }], events: [],
      });
      return json({});
    });
    await context.route("**/*", (route) =>
      new URL(route.request().url()).origin === origin ? route.fallback() : route.abort(),
    );
    const page = await context.newPage();
    await page.goto(origin);
    await page.waitForFunction(() => navigator.serviceWorker.controller !== null);
    const oldAsset = "/assets/old-fixture.js";
    await page.evaluate(async (asset) => {
      const [name] = await caches.keys();
      const cache = await caches.open(name);
      await cache.put(asset, new Response("obsolete"));
    }, oldAsset);
    await page.reload();
    await page.waitForFunction(async (oldAsset) => {
      const manifest = document.querySelector('meta[name="travel-build-assets"]')?.content?.split(" ");
      if (!manifest?.length || await caches.match(oldAsset)) return false;
      const expected = ["ItineraryMap-", "TripPreparation-", "SettingsDialog-"];
      return expected.every((chunk) => manifest.some((asset) => asset.includes(chunk))) &&
        (await Promise.all(manifest.map((asset) => caches.match(asset)))).every(Boolean);
    }, oldAsset);
    await page.getByRole("button", { name: "打开历史导航" }).click();
    await page.getByRole("button", { name: tripTitle }).click();
    await page.waitForFunction((runId) =>
      JSON.parse(localStorage.getItem("travel_agent_offline_trips_v1") || "[]").some((trip) => trip.runId === runId), runId);
    await page.close();

    await context.setOffline(true);
    const offline = await context.newPage();
    offline.setDefaultTimeout(8_000);
    await offline.goto(origin);
    const readOnly = offline.getByText("离线行程仅供查看，联网后可以编辑。", { exact: true });
    await readOnly.waitFor();
    await offline.getByText(tripTitle, { exact: true }).first().waitFor();
    const editTitle = offline.getByRole("button", { name: "行内编辑行程标题" });
    assert.equal(await editTitle.count(), 0);
    await offline.getByRole("tab", { name: "地图", exact: true }).click();
    await offline.getByRole("region", { name: "景点分布地图" }).waitFor();
    assert.equal(await offline.getByRole("button", { name: "补全地图与路线" }).count(), 0);
    await offline.getByRole("tab", { name: "准备", exact: true }).click();
    await offline.getByText("保存行程后即可管理行前准备。", { exact: true }).waitFor();
    await offline.getByRole("button", { name: "关闭行程详情", exact: true }).click();
    await offline.getByRole("button", { name: "设置", exact: true }).click();
    await offline.getByRole("dialog", { name: "规划设置" }).waitFor();
    await offline.reload();
    await readOnly.waitFor();
    await context.setOffline(false);
    await offline.waitForFunction(() => navigator.onLine);
    await offline.getByText("这是离线副本，请从历史打开在线行程后编辑。", { exact: true }).waitFor();
    assert.equal(await editTitle.count(), 0);
    assert.equal(hadRemoteWrite, false);
  } catch (error) {
    const page = context.pages().at(-1);
    await page?.screenshot({ path: `${output}/offline-shell-failure.png`, fullPage: true }).catch(() => {});
    throw new Error([error.message, ...browserErrors].join("\n"), { cause: error });
  } finally {
    await context.close();
    await staticServer?.close();
    await rm(outDir, { recursive: true, force: true });
  }
});
