"use strict";

const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

const sessions = new Map();

function lockProfile(profileDir) {
  const lockPath = `${profileDir}.lock`;
  fs.mkdirSync(path.dirname(lockPath), { recursive: true });
  const owner = JSON.stringify({
    pid: process.pid,
    id: crypto.randomUUID(),
    name: process.title || "node",
    created_at: Date.now(),
  });
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      fs.writeFileSync(lockPath, owner, { flag: "wx", mode: 0o600, encoding: "utf8" });
      return () => {
        try {
          if (fs.readFileSync(lockPath, "utf8") === owner) fs.unlinkSync(lockPath);
        } catch (error) {
          if (error.code !== "ENOENT") throw error;
        }
      };
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
      let previous;
      try { previous = fs.readFileSync(lockPath, "utf8"); }
      catch (readError) { if (readError.code === "ENOENT") continue; throw readError; }
      let pid;
      try { pid = JSON.parse(previous).pid; } catch { /* Unknown owners must not be displaced. */ }
      if (Number.isInteger(pid) && pid > 0) {
        try { process.kill(pid, 0); }
        catch (probeError) {
          if (probeError.code === "ESRCH") {
            try {
              if (fs.readFileSync(lockPath, "utf8") === previous) {
                fs.unlinkSync(lockPath);
                continue;
              }
            } catch (cleanupError) {
              if (cleanupError.code === "ENOENT") continue;
              throw cleanupError;
            }
          }
        }
      }
      throw new Error("REDNOTE_SESSION_BUSY: 已有小红书登录或查询会话占用专用浏览器；请完成当前操作。");
    }
  }
  throw new Error("REDNOTE_SESSION_BUSY: 小红书浏览器正在启动。");
}

async function openPersistentSession(chromium, profileDir, options = {}, preparePage = (page) => page) {
  profileDir = path.resolve(profileDir);
  const { cdpEndpoint, ...launchOptions } = options;
  if (cdpEndpoint) {
    let endpoint;
    try { endpoint = new URL(cdpEndpoint); }
    catch { throw new Error("REDNOTE_CDP_INVALID: 共享浏览器调试入口 URL 无效。"); }
    if (endpoint.protocol !== "http:" || !["127.0.0.1", "localhost", "[::1]"].includes(endpoint.hostname)
        || endpoint.pathname !== "/" || endpoint.username || endpoint.password || endpoint.search || endpoint.hash) {
      throw new Error("REDNOTE_CDP_INVALID: 共享浏览器只允许本机 HTTP 调试入口。");
    }
  }
  const unlock = cdpEndpoint ? () => {} : lockProfile(profileDir);
  let context;
  let page;
  let connectedBrowser;
  try {
    if (cdpEndpoint) {
      try { connectedBrowser = await chromium.connectOverCDP(cdpEndpoint, { timeout: 10_000 }); }
      catch { throw new Error("REDNOTE_SHARED_BROWSER_UNAVAILABLE: 请先运行 scripts/start_rednote_browser.ps1 打开共享浏览器。"); }
      context = connectedBrowser.contexts()[0];
      if (!context) throw new Error("REDNOTE_SHARED_BROWSER_UNAVAILABLE: 共享浏览器没有可用上下文。");
      page = preparePage(await context.newPage());
    } else {
      context = await chromium.launchPersistentContext(profileDir, launchOptions);
      const pages = context.pages();
      page = preparePage(pages[0] || await context.newPage());
      for (const extra of pages.slice(1)) await extra.close();
    }
    let closed = false;
    let inUse = false;
    let attentionRequired = false;
    let seedChecked = false;
    connectedBrowser?.once?.("disconnected", () => { closed = true; });
    const close = async () => {
      if (closed) return;
      closed = true;
      try {
        if (cdpEndpoint) await page.close();
        else await context.close();
      } finally { unlock(); }
    };
    context.once?.("close", () => { closed = true; unlock(); });
    if (cdpEndpoint) page.once?.("close", () => { closed = true; });
    const seedCookies = async (cookies) => {
      if (seedChecked) return;
      seedChecked = true;
      const existing = await context.cookies("https://www.xiaohongshu.com");
      if (existing.length === 0 && cookies.length) await context.addCookies(cookies);
    };
    const leasedContext = new Proxy(context, { get(target, key) {
      if (key === "addCookies") return seedCookies;
      const value = Reflect.get(target, key);
      return typeof value === "function" ? value.bind(target) : value;
    } });
    // Upstream closes its page/browser after every tool; these are leases on one session.
    const leasedPage = new Proxy(page, { get(target, key) {
      if (key === "close") return async () => { inUse = false; };
      if (key === "context") return () => leasedContext;
      const value = Reflect.get(target, key);
      if (typeof value !== "function") return value;
      const failed = (error) => {
          if (/REDNOTE_(AUTH_|ACCESS_|RESULTS_)/.test(error.message || "")) attentionRequired = true;
          throw error;
      };
      return (...args) => {
        try {
          const result = value.apply(target, args);
          return result?.catch ? result.catch(failed) : result;
        } catch (error) { return failed(error); }
      };
    } });
    return {
      context, page, seedCookies, close, get closed() { return closed; },
      browser: {
        newPage: async () => {
          if (inUse) throw new Error("REDNOTE_SESSION_BUSY: 小红书正在执行另一项查询。");
          inUse = true;
          return leasedPage;
        },
        close: async () => { inUse = false; if (attentionRequired) await close(); },
      },
    };
  } catch (error) {
    try {
      if (cdpEndpoint) { if (page) await page.close(); }
      else if (context) await context.close();
    } finally { unlock(); }
    throw error;
  }
}

async function persistentBrowser(chromium, profileDir, options, preparePage) {
  profileDir = path.resolve(profileDir);
  const key = profileDir + (options.cdpEndpoint ? `|${options.cdpEndpoint}` : "");
  let pending = sessions.get(key);
  if (!pending) {
    pending = openPersistentSession(chromium, profileDir, options, preparePage);
    sessions.set(key, pending);
  }
  let session;
  try { session = await pending; }
  catch (error) { sessions.delete(key); throw error; }
  if (session.closed) {
    sessions.delete(key);
    return persistentBrowser(chromium, profileDir, options, preparePage);
  }
  return session.browser;
}

async function closePersistentBrowsers() {
  const pending = [...sessions.values()];
  sessions.clear();
  await Promise.allSettled(pending.map(async (entry) => (await entry).close()));
}

module.exports = { lockProfile, openPersistentSession, persistentBrowser, closePersistentBrowsers };
