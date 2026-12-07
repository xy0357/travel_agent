"use strict";

// This function runs inside the page; return counts and flags, never page text or tokens.
function inspectRednotePage(options = {}) {
  const visible = (node) => {
    if (!node || node.closest?.('[hidden],[aria-hidden="true"],[inert]')) return false;
    const style = getComputedStyle(node);
    const rect = node.getBoundingClientRect();
    return style.display !== "none" && style.visibility !== "hidden"
      && Number(style.opacity || 1) > 0.01 && rect.width > 0 && rect.height > 0;
  };
  const nodes = (selector) => [...document.querySelectorAll(selector)].filter(visible);
  const searchInputs = nodes('#search-input,#search-input-ai,#search-input-in-feeds,input[type="search"],input[placeholder*="搜索"]');
  const searchForm = searchInputs[0]?.closest("form");
  const searchSubmitCount = searchForm
    ? [...searchForm.querySelectorAll('button,[role="button"]')].filter(visible).length
    : 0;
  const cardCount = nodes('.note-item').length;
  const feeds = window.__INITIAL_STATE__?.search?.feeds;
  const feedData = feeds?.value ?? feeds?._value ?? feeds;
  const initialFeedCount = Array.isArray(feedData) ? feedData.length : 0;
  const loginVisible = nodes('.login-container,.login-modal').length > 0;
  const loggedIn = nodes('.user.side-bar-component .channel')
    .some((node) => /^(我|Me)$/.test(node.textContent?.trim() || ""));
  const challengeText = /访问频繁|安全验证|验证身份|请完成.{0,12}验证|IP.{0,30}风险/i;
  const challengeVisible = nodes('[role="dialog"],[aria-modal="true"],[class*="captcha"],[id*="captcha"],[class*="verify"],[id*="verify"]')
    .some((node) => !node.closest?.('.note-item') && challengeText.test(node.innerText || node.textContent || ""));
  const bodyText = document.body?.innerText?.trim() || "";
  // 小红书的 IP 风控单独成页（/website-login/error?error_code=300012），与“未登录”无关。
  // 只在页面确实没有结果时判定，避免笔记正文里的“IP风险”字样被误伤。
  const noContent = cardCount === 0 && initialFeedCount === 0;
  const ipRisk = noContent && (
    /\/website-login\/error/.test(location.pathname)
    || /error_code=300012/.test(location.search)
    || /IP.{0,20}风险|切换可靠网络环境/.test(bodyText)
  );
  const barrierPage = cardCount === 0 && initialFeedCount === 0 && !loginVisible
    && bodyText.length < 600 && /访问频繁|请完成.{0,12}验证|IP.{0,30}风险/i.test(bodyText);
  const emptyVisible = nodes('[role="status"],[class*="empty"],[class*="no-result"]')
    .some((node) => /暂无相关|没有找到|无搜索结果/.test(node.innerText || node.textContent || ""));
  let state = "unknown";
  if (ipRisk) state = "ip_risk";
  else if (challengeVisible || barrierPage) state = "restricted";
  else if (loginVisible) state = "login";
  else if (cardCount || initialFeedCount) state = "results";
  else if (emptyVisible) state = "empty";
  else if (loggedIn) state = "ready";
  const snapshot = {
    state, host: location.hostname,
    path: location.pathname.split('/').slice(0, 2).join('/') || '/',
    logged_in: loggedIn, login_visible: loginVisible,
    ip_risk: ipRisk,
    challenge_visible: challengeVisible || barrierPage,
    card_count: cardCount, initial_feed_count: initialFeedCount,
    search_input_count: searchInputs.length,
    search_form_submit_count: searchSubmitCount,
  };
  if (options.waitFor === "auth" && !loggedIn && !["login", "restricted", "ip_risk"].includes(state)) return false;
  return snapshot;
}

async function readPageState(page) {
  try {
    return await page.evaluate(inspectRednotePage);
  } catch {
    return { state: "unknown" };
  }
}

function pageStateError(code, message, snapshot = {}) {
  const safe = {};
  for (const key of ["state", "host", "path", "logged_in", "login_visible", "ip_risk", "challenge_visible", "card_count", "initial_feed_count", "search_input_count", "search_form_submit_count", "search_stage", "http_status", "navigation_attempts", "navigation_elapsed_ms", "navigation_state"]) {
    if (snapshot[key] !== undefined) safe[key] = snapshot[key];
  }
  return new Error(`${code}: ${message} diagnostics=${JSON.stringify(safe)}`);
}

module.exports = { inspectRednotePage, readPageState, pageStateError };
