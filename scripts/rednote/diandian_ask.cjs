"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

function loadPlaywright() {
  const candidates = [
    process.env.PLAYWRIGHT_MODULE_PATH,
    process.env.REDNOTE_PLAYWRIGHT_MODULE,
    path.resolve(__dirname, "../../web/node_modules/playwright"),
    path.resolve(__dirname, "../../.mcp/playwright/node_modules/playwright"),
    path.resolve(__dirname, "node_modules/playwright"),
    "playwright",
  ].filter(Boolean);
  for (const candidate of candidates) {
    try {
      if (candidate !== "playwright" && !fs.existsSync(candidate)) continue;
      const mod = require(candidate);
      if (mod && mod.chromium) return mod;
    } catch {
      /* Try next candidate */
    }
  }
  throw new Error("DIANDIAN_PLAYWRIGHT_MISSING");
}

async function ask({ adapterPath, endpoint, question, timeout, sourceLimit }, browserType) {
  let url;
  try {
    url = new URL(endpoint);
  } catch {
    throw new Error("REDNOTE_CDP_INVALID");
  }
  if (url.protocol !== "http:" || !["127.0.0.1", "localhost", "[::1]"].includes(url.hostname)
      || url.pathname !== "/" || url.username || url.password || url.search || url.hash) {
    throw new Error("REDNOTE_CDP_INVALID");
  }
  const targetBrowser = browserType || loadPlaywright().chromium;
  const { buildAskEvaluateJs, buildAskResult } = await import(pathToFileURL(adapterPath).href);
  const browser = await targetBrowser.connectOverCDP(endpoint, { timeout: 10000 });
  const context = browser.contexts()[0];
  if (!context) throw new Error("REDNOTE_SHARED_BROWSER_UNAVAILABLE");
  const page = await context.newPage();
  let closing = false;
  const closePage = async () => {
    if (closing) return;
    closing = true;
    try {
      await page.close();
    } catch {
      /* Page or browser already closed */
    }
  };
  const onAbort = () => {
    void closePage().finally(() => process.exit(1));
  };
  process.once("SIGINT", onAbort);
  process.once("SIGTERM", onAbort);
  if (process.stdin && typeof process.stdin.on === "function") {
    process.stdin.resume();
    if (typeof process.stdin.unref === "function") process.stdin.unref();
    process.stdin.once("end", onAbort);
  }
  try {
    await page.goto("https://www.xiaohongshu.com/ai_chat", { waitUntil: "domcontentloaded", timeout: 20000 });
    await page.waitForFunction(() => window.webpackChunkxhs_pc_web
      && document.querySelector('textarea,[contenteditable="true"],[role="textbox"]'), undefined, { timeout: 10000 });
    // shortcut: the scene mounts after the editor; replace with a readiness signal when upstream exposes one.
    await page.waitForTimeout(1500);
    const result = await page.evaluate(buildAskEvaluateJs(question, timeout, sourceLimit));
    if (!result?.ok) {
      const code = result?.error === "answer_timeout" ? "DIANDIAN_TIMEOUT"
        : result?.error === "send_message_failed" ? "AUTH_REQUIRED" : "DIANDIAN_PAGE_CHANGED";
      throw new Error(code);
    }
    return buildAskResult(result);
  } finally {
    process.removeListener("SIGINT", onAbort);
    process.removeListener("SIGTERM", onAbort);
    if (process.stdin && typeof process.stdin.removeListener === "function") {
      process.stdin.removeListener("end", onAbort);
      if (typeof process.stdin.pause === "function") process.stdin.pause();
    }
    // The browser belongs to the user; only release this query's page.
    await closePage();
  }
}

module.exports = { ask };

if (require.main === module) {
  const [adapterPath, endpoint, question, seconds, limit] = process.argv.slice(2);
  ask({ adapterPath, endpoint, question, timeout: Number(seconds), sourceLimit: Number(limit) })
    .then(result => process.stdout.write(JSON.stringify(result), () => process.exit(0)))
    .catch(error => {
      const code = /^(?:DIANDIAN_PLAYWRIGHT_MISSING|REDNOTE_CDP_INVALID|REDNOTE_SHARED_BROWSER_UNAVAILABLE|DIANDIAN_TIMEOUT|AUTH_REQUIRED|DIANDIAN_PAGE_CHANGED)$/.test(error.message)
        ? error.message : "DIANDIAN_BROWSER_ERROR";
      process.stdout.write(JSON.stringify({ ok: false, error: { code } }), () => process.exit(1));
    });
}
