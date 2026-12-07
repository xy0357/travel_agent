"use strict";

const Module = require("node:module");
const { performance } = require("node:perf_hooks");
const { inspectRednotePage, readPageState, pageStateError } = require("./rednote_page_state.cjs");
const { persistentBrowser, closePersistentBrowsers } = require("./rednote_session.cjs");
const PATCHED = Symbol.for("travel-agent.rednote-navigation-patched");
const NAVIGATION_TIMEOUT_MS = 45_000;
const NAVIGATION_BUDGET_MS = 90_000;
const RESULTS_TIMEOUT_MS = 90_000;
const EDGE_CHANNEL = "msedge";
const AUTH_TIMEOUT_MS = 15_000;
const NOTE_PATH = /^\/(?:explore|discovery\/item)\/[a-f0-9]{24}\/?$/i;
const TRANSIENT_NAVIGATION_ERROR = /net::ERR_(CONNECTION_RESET|CONNECTION_CLOSED|EMPTY_RESPONSE)\b/;
const SEARCH_INPUT = ['#search-input-in-feeds', '#search-input']
  .map((selector) => `${selector}:visible:not([aria-hidden="true"])`).join(',');
const SEARCH_SUBMIT = [
  '.search-box-in-content .single-line-search-btn:visible:not([aria-hidden="true"])',
  '.search-box-in-content .submit-button-wrapper:not(.disabled):visible:not([aria-hidden="true"])',
].join(',');

function isSearchResultsPage(value) {
  const url = value instanceof URL ? value : new URL(typeof value === "string" ? value : value.href);
  return isRednoteUrl(url) && /^\/search_result(?:_ai)?\/?$/.test(url.pathname);
}

function matchesSearchResult(url, keyword) {
  if (!isSearchResultsPage(url)) return false;
  const actual = url.searchParams.get("keyword");
  if (actual === keyword) return true;
  try { return decodeURIComponent(actual || "") === keyword; }
  catch { return false; }
}

// 海外版 rednote.com 与国内版不共享登录态；本项目只用国内版。
function isOverseasHost(value) {
  try {
    const url = new URL(typeof value === "string" ? value : value.href);
    return url.hostname === "rednote.com" || url.hostname.endsWith(".rednote.com");
  } catch {
    return false;
  }
}

function domesticUrl(value) {
  const url = new URL(typeof value === "string" ? value : value.href);
  url.protocol = "https:";
  url.host = "www.xiaohongshu.com";
  return url.toString();
}

async function navigateReadOnly(page, originalGoto, url, options) {
  const started = performance.now();
  const budget = options.timeout > 0 ? Math.min(options.timeout, NAVIGATION_BUDGET_MS) : NAVIGATION_BUDGET_MS;
  const remaining = () => Math.max(0, budget - (performance.now() - started));
  const record = (attempts, state) => {
    const diagnostic = {
      navigation_attempts: attempts,
      navigation_elapsed_ms: Math.round(performance.now() - started),
      navigation_state: state,
    };
    page.rednoteNavigation = diagnostic;
    process.stderr.write(`[rednote-navigation] ${JSON.stringify(diagnostic)}\n`);
    return diagnostic;
  };
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const response = await originalGoto(url, {
        ...options, timeout: Math.max(1, Math.min(NAVIGATION_TIMEOUT_MS, Math.ceil(remaining()))),
      });
      record(attempt + 1, "succeeded");
      const currentUrl = typeof page.url === "function" ? page.url() : url;
      if (isOverseasHost(currentUrl)) {
        // 被重定向到海外版：回退国内版一次，仍不行就明确报地区重定向，
        // 不能让它冒充“登录态未确认”。
        const diagnostic = record(attempt + 1, "region_redirect");
        Object.assign(diagnostic, { host: "www.rednote.com" });
        if (remaining() > 0) {
          try {
            await originalGoto(domesticUrl(url), {
              ...options,
              timeout: Math.max(1, Math.min(NAVIGATION_TIMEOUT_MS, Math.ceil(remaining()))),
            });
          } catch {
            // 回退失败按最终 host 判定，不吞掉原本的重定向结论。
          }
        }
        if (isOverseasHost(typeof page.url === "function" ? page.url() : currentUrl)) {
          throw pageStateError(
            "REDNOTE_REGION_REDIRECT",
            "访问小红书被重定向到海外版 rednote.com；本项目只使用国内版 xiaohongshu.com。",
            diagnostic,
          );
        }
        record(attempt + 1, "recovered_domestic");
      }
      return response;
    } catch (error) {
      const cancelled = error?.name === "AbortError" || /net::ERR_ABORTED\b/.test(String(error?.message || "")) || page.isClosed?.();
      const timedOut = error?.name === "TimeoutError";
      const transient = TRANSIENT_NAVIGATION_ERROR.test(String(error?.message || ""));
      const diagnostic = record(attempt + 1, cancelled ? "cancelled" : timedOut ? "timeout" : transient ? "network_error" : "failed");
      if (cancelled || !timedOut && !transient) throw error;
      // Page inspection is also bounded: a stalled diagnostic must not consume
      // an unbounded amount of the navigation's remaining budget.
      let timer;
      const snapshot = remaining() > 0 ? await Promise.race([
        readPageState(page),
        new Promise((resolve) => { timer = setTimeout(() => resolve({ state: "unknown" }), Math.min(1000, remaining())); }),
      ]).finally(() => clearTimeout(timer)) : { state: "unknown" };
      Object.assign(snapshot, diagnostic);
      if (snapshot.state === "restricted") throw pageStateError("REDNOTE_ACCESS_RESTRICTED", "页面出现可见安全验证。", snapshot);
      if (snapshot.state === "login") throw pageStateError("REDNOTE_AUTH_REQUIRED", "页面要求重新登录。", snapshot);
      if (page.isClosed?.()) throw error;
      if (attempt === 1 || remaining() <= 0) {
        snapshot.navigation_elapsed_ms = Math.round(performance.now() - started);
        throw pageStateError(
          timedOut ? "REDNOTE_NAVIGATION_TIMEOUT" : "REDNOTE_NETWORK_ERROR",
          timedOut ? "只读页面导航超时，已停止有界恢复。" : "只读页面导航连接中断，单次恢复未成功。",
          snapshot,
        );
      }
    }
  }
}

async function searchWithinPage(page, target, originalGoto, navigationOptions) {
  const keyword = (target.searchParams.get("keyword") || "").trim();
  if (!keyword) throw pageStateError("REDNOTE_RESULTS_UNAVAILABLE", "站内搜索关键词为空。");
  let stage = "prepare_search";
  try {
    const current = new URL(page.url());
    if (!isRednoteUrl(current) || current.pathname !== "/explore") {
      stage = "open_explore";
      await originalGoto(`${target.origin}/explore`, navigationOptions);
      stage = "confirm_login";
      await waitForLoginState(page);
    }
    stage = "locate_search_box";
    const input = page.locator(SEARCH_INPUT).first();
    stage = "click_search_box";
    await input.click({ timeout: AUTH_TIMEOUT_MS });
    stage = "fill_search_box";
    await input.fill(keyword, { timeout: AUTH_TIMEOUT_MS });
    stage = "verify_search_box";
    if (await input.inputValue({ timeout: AUTH_TIMEOUT_MS }) !== keyword) {
      throw new Error("Search input did not retain its value");
    }
    const navigation = page.waitForURL((url) => matchesSearchResult(url, keyword), {
      timeout: RESULTS_TIMEOUT_MS, waitUntil: "domcontentloaded",
    }).then(() => true, () => false);
    stage = "submit_search_box";
    const usesEnter = await input.evaluate((node) => node.tagName.toLowerCase() !== "textarea");
    if (!usesEnter) {
      stage = "submit_search_button";
      await page.locator(SEARCH_SUBMIT).first().click({ timeout: AUTH_TIMEOUT_MS });
    } else {
      await input.press("Enter", { timeout: AUTH_TIMEOUT_MS });
    }
    stage = "wait_search_results_route";
    if (!await navigation) throw new Error("Site search did not reach matching results");
    stage = "wait_search_result_cards";
    await page.waitForSelector(".feeds-container .note-item", { timeout: RESULTS_TIMEOUT_MS });
  } catch (error) {
    if (/^REDNOTE_(?:NAVIGATION_TIMEOUT|NETWORK_ERROR|AUTH_REQUIRED|ACCESS_RESTRICTED|IP_RISK|REGION_REDIRECT|AUTH_UNCONFIRMED):/.test(String(error?.message || ""))) throw error;
    const snapshot = await readPageState(page);
    snapshot.search_stage = stage;
    if (snapshot.state === "ip_risk") throw pageStateError("REDNOTE_IP_RISK", "站内搜索出现IP风险提示。", snapshot);
    if (snapshot.state === "restricted") throw pageStateError("REDNOTE_ACCESS_RESTRICTED", "站内搜索出现可见安全验证。", snapshot);
    if (snapshot.state === "login") throw pageStateError("REDNOTE_AUTH_REQUIRED", "站内搜索要求登录。", snapshot);
    throw pageStateError("REDNOTE_RESULTS_UNAVAILABLE", "站内搜索未完成：请检查可见搜索框、提交状态与笔记结果。", snapshot);
  }
  return null;
}

async function waitForLoginState(page) {
  try {
    await page.waitForFunction(inspectRednotePage, { waitFor: "auth" }, { timeout: AUTH_TIMEOUT_MS });
  } catch (error) {
    if (error.name !== "TimeoutError") throw error;
    throw pageStateError("REDNOTE_AUTH_UNCONFIRMED", "登录组件未就绪，无法确认登录状态。", await readPageState(page));
  }
  const snapshot = await readPageState(page);
  if (snapshot.state === "ip_risk") {
    throw pageStateError(
      "REDNOTE_IP_RISK",
      "小红书判定当前出口 IP 存在风险（error_code=300012），需切换可靠网络环境后重试。",
      snapshot,
    );
  }
  if (snapshot.state === "restricted") throw pageStateError("REDNOTE_ACCESS_RESTRICTED", "页面出现可见安全验证。", snapshot);
  if (snapshot.state === "login") throw pageStateError("REDNOTE_AUTH_REQUIRED", "页面出现可见登录弹窗。", snapshot);
  if (snapshot.logged_in !== true) throw pageStateError("REDNOTE_AUTH_UNCONFIRMED", "登录标志在页面刷新后尚未确认。", snapshot);
}

function isRednoteUrl(value) {
  try {
    const url = new URL(typeof value === "string" ? value : value.href);
    return url.hostname === "xiaohongshu.com" || url.hostname.endsWith(".xiaohongshu.com");
  } catch {
    return false;
  }
}

function patchPage(page) {
  if (!page || page[PATCHED]) return page;
  const originalGoto = page.goto.bind(page);
  const rednoteGoto = (url, options) => navigateReadOnly(page, originalGoto, url, options);
  let detailNavigation = false;
  page.goto = async (url, options) => {
    detailNavigation = false;
    if (!isRednoteUrl(url)) return originalGoto(url, options);
    const navigationOptions = { ...(options || {}) };
    if (navigationOptions.waitUntil === undefined) {
      navigationOptions.waitUntil = "domcontentloaded";
    }
    const target = new URL(typeof url === "string" ? url : url.href);
    detailNavigation = NOTE_PATH.test(target.pathname);
    if (/^\/search_result(?:_ai)?\/?$/.test(target.pathname) && target.searchParams.has("keyword")) {
      page.rednoteHttpStatus = undefined;
      return searchWithinPage(page, target, rednoteGoto, navigationOptions);
    }
    const response = await rednoteGoto(url, navigationOptions);
    page.rednoteHttpStatus = typeof response?.status === "function" ? response.status() : undefined;
    const pathname = new URL(typeof url === "string" ? url : url.href).pathname;
    if ((pathname === "/" || pathname === "/explore") && page.waitForFunction && page.evaluate) {
      await waitForLoginState(page);
    }
    return response;
  };
  const originalWaitForSelector = page.waitForSelector?.bind(page);
  if (originalWaitForSelector) {
    page.waitForSelector = (selector, options) => {
      const currentUrl = typeof page.url === "function" ? page.url() : "";
      if ([".note-container", ".media-container"].includes(selector) && (detailNavigation
        || isRednoteUrl(currentUrl) && NOTE_PATH.test(new URL(currentUrl).pathname))) {
        // The upstream reader only needs text; delayed media must not block it.
        const target = selector === ".media-container"
          ? ".media-container, .note-container .note-scroller .note-content .note-text" : selector;
        return originalWaitForSelector(target, {
          ...(options || {}), timeout: Math.min(options?.timeout > 0 ? options.timeout : AUTH_TIMEOUT_MS, AUTH_TIMEOUT_MS),
        }).catch(async (error) => {
          if (error?.name !== "TimeoutError" || page.isClosed?.()) throw error;
          const snapshot = await readPageState(page);
          if (page.isClosed?.()) throw error;
          if (snapshot.state === "ip_risk") throw pageStateError("REDNOTE_IP_RISK", "笔记页出现IP风险提示。", snapshot);
          if (snapshot.state === "restricted") throw pageStateError("REDNOTE_ACCESS_RESTRICTED", "笔记页出现安全验证。", snapshot);
          if (snapshot.state === "login") throw pageStateError("REDNOTE_AUTH_REQUIRED", "笔记页要求重新登录。", snapshot);
          if (snapshot.logged_in !== true) throw pageStateError("REDNOTE_AUTH_UNCONFIRMED", "笔记页登录状态尚未确认。", snapshot);
          throw pageStateError("REDNOTE_DETAIL_UNAVAILABLE", "当前笔记未加载可读取内容，保留未核验并尝试其他候选。", snapshot);
        });
      }
      if (selector !== ".feeds-container") {
        return originalWaitForSelector(selector, options);
      }
      return originalWaitForSelector(selector, {
        ...(options || {}),
        timeout: Math.max(options?.timeout || 0, RESULTS_TIMEOUT_MS),
      }).catch(async (error) => {
        if (error?.name !== "TimeoutError") throw error;
        const snapshot = { ...await readPageState(page), http_status: page.rednoteHttpStatus };
        if (snapshot.state === "ip_risk") {
          throw pageStateError("REDNOTE_IP_RISK", "搜索页出现IP风险提示。", snapshot);
        }
        if (snapshot.state === "restricted") {
          throw pageStateError("REDNOTE_ACCESS_RESTRICTED", "搜索页出现可见安全验证。", snapshot);
        }
        if (snapshot.state === "login") {
          throw pageStateError("REDNOTE_AUTH_REQUIRED", "搜索页出现可见登录弹窗。", snapshot);
        }
        throw pageStateError("REDNOTE_RESULTS_UNAVAILABLE", "搜索页结果容器未出现；需复核页面结构或加载状态。", snapshot);
      });
    };
  }
  const originalQueryAll = page.$$?.bind(page);
  if (originalQueryAll) {
    page.$$ = async (selector) => {
      const elements = await originalQueryAll(selector);
      if (selector === ".feeds-container .note-item") {
        for (const element of elements) {
          const originalEval = element.$eval.bind(element);
          const index = elements.indexOf(element);
          element.$eval = (childSelector, ...args) => {
            if (childSelector === "a.cover.mask.ld" && page.locator) {
              return page.locator(selector).nth(index).locator("a.cover.mask").evaluate(...args);
            }
            return originalEval(childSelector === "a.cover.mask.ld" ? "a.cover.mask" : childSelector, ...args);
          };
        }
      }
      return elements;
    };
  }
  Object.defineProperty(page, PATCHED, { value: true });
  return page;
}

function patchBrowser(browser) {
  if (!browser || browser[PATCHED]) return browser;
  const originalNewPage = browser.newPage.bind(browser);
  browser.newPage = async (...args) => patchPage(await originalNewPage(...args));
  Object.defineProperty(browser, PATCHED, { value: true });
  return browser;
}

function patchChromium(chromium) {
  if (!chromium || chromium[PATCHED]) return chromium;
  const originalLaunch = chromium.launch.bind(chromium);
  chromium.launch = async (options = {}) => {
    const browserOptions = { ...options };
    delete browserOptions.proxy;
    browserOptions.args = [...(browserOptions.args || []).filter((arg) => !/^--proxy-(server|pac-url|bypass-list)(=|$)/.test(arg) && arg !== "--no-proxy-server"), "--no-proxy-server"];
    if (process.env.REDNOTE_HEADLESS === "1") browserOptions.headless = true;
    if (!browserOptions.channel && !browserOptions.executablePath) {
      browserOptions.channel = EDGE_CHANNEL;
    }
    if (process.env.REDNOTE_PROFILE_DIR) {
      if (process.env.REDNOTE_CDP_ENDPOINT) browserOptions.cdpEndpoint = process.env.REDNOTE_CDP_ENDPOINT;
      return persistentBrowser(chromium, process.env.REDNOTE_PROFILE_DIR, browserOptions, patchPage);
    }
    return patchBrowser(await originalLaunch(browserOptions));
  };
  Object.defineProperty(chromium, PATCHED, { value: true });
  return chromium;
}

function silenceUpstreamLogger(resolved, loaded) {
  const normalized = typeof resolved === "string" ? resolved.replaceAll("\\", "/") : "";
  if (/\/rednote-mcp\/dist\/utils\/logger\.js$/i.test(normalized) && loaded?.default) {
    // The upstream logger records complete MCP messages and signed note URLs.
    loaded.default.silent = true;
  }
  return loaded;
}

const originalLoad = Module._load;
Module._load = function loadWithRednoteNavigationPatch(request, parent, isMain) {
  const loaded = originalLoad.call(this, request, parent, isMain);
  if (request === "playwright" && loaded && loaded.chromium) {
    patchChromium(loaded.chromium);
  }
  if (parent?.filename?.includes("rednote-mcp") && /(?:^|\/)logger$/.test(request)) {
    silenceUpstreamLogger(Module._resolveFilename(request, parent, isMain), loaded);
  }
  return loaded;
};

for (const signal of ["SIGINT", "SIGTERM"]) {
  process.once(signal, () => { closePersistentBrowsers().finally(() => process.exit(0)); });
}
process.stdin.once("end", () => { closePersistentBrowsers(); });

module.exports = { patchBrowser, patchChromium, patchPage, isSearchResultsPage, matchesSearchResult, silenceUpstreamLogger };
