"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const { performance } = require("node:perf_hooks");
const { patchChromium, patchPage, isSearchResultsPage, matchesSearchResult, silenceUpstreamLogger } = require("../../scripts/rednote/rednote_page_load.cjs");
const { inspectRednotePage } = require("../../scripts/rednote/rednote_page_state.cjs");

function searchPageFixture({ currentUrl = "https://www.xiaohongshu.com/explore", failure, submitFailure, navigationFailure, inputTag = "textarea", modernTextarea = false, state = "results" } = {}) {
  const calls = [];
  let value = "";
  const input = {
    click: async () => { calls.push(["click"]); if (failure) throw new Error("private page contents"); },
    fill: async (keyword) => { value = keyword; calls.push(["fill", keyword]); },
    inputValue: async () => value,
    evaluate: async (fn) => fn({ tagName: inputTag, closest: () => modernTextarea ? {} : null }),
    press: async (key) => { calls.push(["press", key]); },
  };
  const submit = { click: async () => {
    calls.push(["submit_click"]);
    if (submitFailure) throw new Error("private submit details");
  } };
  const page = {
    url: () => currentUrl,
    goto: async (url) => { calls.push(["goto", url]); return null; },
    locator: (selector) => { calls.push(["locator", selector]); return { first: () => selector.includes("submit-button-wrapper") ? submit : input }; },
    waitForURL: async (predicate) => {
      if (navigationFailure) throw Object.assign(new Error("private navigation details"), { name: "TimeoutError" });
      assert.equal(predicate(new URL("https://www.xiaohongshu.com/search_result_ai?keyword=上一次搜索")), false);
      assert.equal(predicate(new URL(`https://www.xiaohongshu.com/search_result_ai?keyword=${encodeURIComponent(encodeURIComponent(value))}`)), true);
      calls.push(["wait_url"]);
    },
    waitForSelector: async (selector) => { calls.push(["wait_selector", selector]); },
    waitForFunction: async () => {},
    evaluate: async () => ({ state, logged_in: state !== "login" }),
  };
  return { page: patchPage(page), calls };
}

test("keyword searches use the visible site search for both result page variants", async () => {
  for (const path of ["search_result", "search_result_ai"]) {
    const { page, calls } = searchPageFixture();
    await page.goto(`https://www.xiaohongshu.com/${path}?keyword=${encodeURIComponent("杭州 西湖 漫步")}`);
    assert.equal(calls.some(([action]) => action === "goto"), false, `${path} must not navigate to a search URL`);
    assert.deepEqual(calls.filter(([action]) => ["click", "fill", "press", "submit_click"].includes(action)), [
      ["click"], ["fill", "杭州 西湖 漫步"], ["submit_click"],
    ]);
    assert.match(calls[0][1], /#search-input-in-feeds:visible:not\(\[aria-hidden="true"\]\)/);
    assert(calls.some(([action, selector]) => action === "wait_selector" && selector === ".feeds-container .note-item"));
  }
});

test("a standard search input retains Enter submission", async () => {
  const { page, calls } = searchPageFixture({ inputTag: "input" });
  await page.goto("https://www.xiaohongshu.com/search_result?keyword=travel");
  assert(calls.some(([action, key]) => action === "press" && key === "Enter"));
  assert.equal(calls.some(([action]) => action === "submit_click"), false);
});

test("the current wendian textarea submits through the visible search button", async () => {
  const { page, calls } = searchPageFixture({ modernTextarea: true });
  await page.goto("https://www.xiaohongshu.com/search_result?keyword=travel");
  assert.equal(calls.some(([action]) => action === "press"), false);
  assert(calls.some(([action]) => action === "submit_click"));
  assert(calls.some(([action, selector]) => action === "locator" && selector.includes(".single-line-search-btn:visible")));
  assert(calls.some(([action]) => action === "wait_url"));
  assert(calls.some(([action, selector]) => action === "wait_selector" && selector === ".feeds-container .note-item"));
});

test("a modern textarea that inserts a newline on Enter submits through its visible search button", async () => {
  const calls = [];
  const keyword = "成都 亲子 两天 攻略";
  let value = "";
  let currentUrl = "https://www.xiaohongshu.com/explore";
  let resolveNavigation;
  let rejectNavigation;
  let matches;
  const input = {
    click: async () => { calls.push("focus_input"); },
    fill: async (text) => { value = text; },
    inputValue: async () => value,
    evaluate: async (fn) => fn({ tagName: "TEXTAREA", closest: () => ({}) }),
    press: async () => {
      calls.push("enter_inserted_newline");
      value += "\n";
      rejectNavigation(Object.assign(new Error("No search was submitted"), { name: "TimeoutError" }));
    },
  };
  const submit = {
    click: async () => {
      calls.push("click_search_button");
      currentUrl = `https://www.xiaohongshu.com/search_result_ai?keyword=${encodeURIComponent(encodeURIComponent(keyword))}`;
      assert.equal(matches(new URL(currentUrl)), true);
      resolveNavigation();
    },
  };
  const page = patchPage({
    url: () => currentUrl,
    goto: async () => { throw new Error("Must use the page search UI"); },
    locator: (selector) => ({ first: () => {
      if (selector.includes("#search-input")) return input;
      assert.match(selector, /\.single-line-search-btn/);
      return submit;
    } }),
    waitForURL: (predicate) => {
      matches = predicate;
      return new Promise((resolve, reject) => {
        resolveNavigation = resolve;
        rejectNavigation = reject;
      });
    },
    waitForSelector: async (selector) => {
      assert.equal(new URL(currentUrl).pathname, "/search_result_ai");
      assert.equal(selector, ".feeds-container .note-item");
      calls.push("confirmed_result_cards");
    },
    evaluate: async () => ({ state: "ready", path: "/explore", logged_in: true }),
  });
  await page.goto(`https://www.xiaohongshu.com/search_result?keyword=${encodeURIComponent(keyword)}`);
  assert.equal(value, keyword);
  assert.deepEqual(calls, ["focus_input", "click_search_button", "confirmed_result_cards"]);
});

test("a textarea waits for its actual enabled submit control and reports failures safely", async () => {
  const { page, calls } = searchPageFixture({ submitFailure: true });
  await assert.rejects(page.goto("https://www.xiaohongshu.com/search_result?keyword=travel"), (error) => {
    assert.match(error.message, /REDNOTE_RESULTS_UNAVAILABLE/);
    assert.match(error.message, /submit_search_button/);
    assert.equal(error.message.includes("private submit details"), false);
    return true;
  });
  assert(calls.some(([action, selector]) => action === "locator" && selector.includes(".submit-button-wrapper:not(.disabled):visible")));
  assert.equal(calls.some(([action]) => action === "press" || action === "goto"), false);
});

test("search from root or another page opens the visible search page before using its input", async () => {
  for (const currentUrl of ["about:blank", "https://www.xiaohongshu.com/"]) {
    const { page, calls } = searchPageFixture({ currentUrl });
    await page.goto("https://www.xiaohongshu.com/search_result?keyword=travel");
    assert.deepEqual(calls.filter(([action]) => action === "goto"), [["goto", "https://www.xiaohongshu.com/explore"]]);
    assert.equal(calls.some(([action, selector]) => action === "locator" && selector.includes("#search-input-in-feeds")), true);
    assert.equal(calls.some(([action, selector]) => action === "locator" && selector.includes("#search-input-ai")), false);
  }
});

test("a failed site search is explicit and never falls back to URL navigation", async () => {
  for (const [state, code] of [["results", "REDNOTE_RESULTS_UNAVAILABLE"], ["login", "REDNOTE_AUTH_REQUIRED"], ["restricted", "REDNOTE_ACCESS_RESTRICTED"]]) {
    const { page, calls } = searchPageFixture({ failure: true, state });
    await assert.rejects(page.goto("https://www.xiaohongshu.com/search_result?keyword=travel"),
      (error) => error.message.startsWith(code) && !error.message.includes("private page contents"));
    assert.equal(calls.some(([action]) => action === "goto"), false);
    assert.equal(calls.some(([action]) => action === "press"), false);
  }
});

test("a submitted search that does not navigate reports a safe submit stage", async () => {
  const { page } = searchPageFixture({ navigationFailure: true });
  await assert.rejects(page.goto("https://www.xiaohongshu.com/search_result?keyword=travel"), (error) => {
    assert.match(error.message, /REDNOTE_RESULTS_UNAVAILABLE/);
    assert.match(error.message, /\"search_stage\":\"wait_search_results_route\"/);
    assert.equal(error.message.includes("private navigation details"), false);
    return true;
  });
});

test("result matching accepts observed site encoding but rejects stale keywords, notes and foreign hosts", () => {
  for (const path of ["search_result", "search_result_ai"]) {
    for (const encode of [encodeURIComponent, (value) => encodeURIComponent(encodeURIComponent(value))]) {
      assert(matchesSearchResult(new URL(`https://www.xiaohongshu.com/${path}?keyword=${encode("杭州 西湖")}`), "杭州 西湖"));
    }
  }
  for (const url of [
    "https://www.xiaohongshu.com/search_result?keyword=上海", "https://www.xiaohongshu.com/explore?keyword=杭州",
    "https://example.com/search_result?keyword=杭州", "https://www.xiaohongshu.com/search_result/note?keyword=杭州",
    "https://www.xiaohongshu.com/search_result?keyword=%XX",
  ]) assert.equal(matchesSearchResult(new URL(url), "杭州"), false);
});

test("search result routing recognizes both site results pages without direct keyword navigation", () => {
  assert.equal(isSearchResultsPage(new URL("https://www.xiaohongshu.com/search_result")), true);
  assert.equal(isSearchResultsPage(new URL("https://www.xiaohongshu.com/search_result_ai")), true);
  assert.equal(isSearchResultsPage(new URL("https://www.xiaohongshu.com/explore")), false);
  assert.equal(isSearchResultsPage(new URL("https://example.com/search_result")), false);
});

test("RedNote navigation waits for DOM with a 45 second attempt limit", async () => {
  const calls = [];
  const page = { goto: async (...args) => (calls.push(args), "loaded") };
  patchPage(page);

  assert.equal(await page.goto("https://www.xiaohongshu.com/"), "loaded");
  assert.deepEqual(calls, [["https://www.xiaohongshu.com/", {
    waitUntil: "domcontentloaded",
    timeout: 45_000,
  }]]);
});

test("non-RedNote navigation and explicit Playwright options are preserved", async () => {
  const calls = [];
  const page = { goto: async (...args) => (calls.push(args), "loaded") };
  patchPage(page);
  await page.goto("https://example.com/");
  await page.goto("https://www.xiaohongshu.com/search_result", {
    waitUntil: "commit",
    timeout: 5_000,
  });

  assert.deepEqual(calls, [
    ["https://example.com/", undefined],
    ["https://www.xiaohongshu.com/search_result", { waitUntil: "commit", timeout: 5_000 }],
  ]);
});

test("one transient read-only navigation reset is recovered within the same timeout", async () => {
  let attempts = 0;
  const page = {
    goto: async (_url, options) => {
      attempts++;
      assert(options.timeout > 0 && options.timeout <= 5000);
      if (attempts === 1) throw new Error("net::ERR_CONNECTION_RESET private-url");
      return "loaded";
    },
    evaluate: async () => ({ state: "unknown" }),
  };
  patchPage(page);
  assert.equal(await page.goto("https://www.xiaohongshu.com/explore", { timeout: 5000 }), "loaded");
  assert.equal(attempts, 2);
});

test("persistent navigation resets stop after one recovery and redact upstream details", async () => {
  let attempts = 0;
  const page = {
    goto: async () => { attempts++; throw new Error("net::ERR_CONNECTION_RESET private-token"); },
    evaluate: async () => ({ state: "unknown" }),
  };
  patchPage(page);
  await assert.rejects(page.goto("https://www.xiaohongshu.com/"), (error) =>
    error.message.startsWith("REDNOTE_NETWORK_ERROR:") && !error.message.includes("private-token"));
  assert.equal(attempts, 2);
});

test("a first navigation timeout recovers once with its own remaining budget", async (t) => {
  let elapsed = 0;
  t.mock.method(performance, "now", () => elapsed);
  const timeouts = [];
  const page = {
    goto: async (_url, options) => {
      timeouts.push(options.timeout);
      if (timeouts.length === 1) {
        elapsed += options.timeout;
        throw Object.assign(new Error("private navigation URL"), { name: "TimeoutError" });
      }
      return "loaded";
    },
    evaluate: async () => ({ state: "unknown" }),
  };
  patchPage(page);

  assert.equal(await page.goto("https://www.xiaohongshu.com/"), "loaded");
  assert.deepEqual(timeouts, [45_000, 45_000]);
  assert.deepEqual(page.rednoteNavigation, {
    navigation_attempts: 2, navigation_elapsed_ms: 45_000, navigation_state: "succeeded",
  });
});

test("two navigation timeouts stop at 90 seconds with sanitized diagnostics", async (t) => {
  let elapsed = 0;
  let attempts = 0;
  t.mock.method(performance, "now", () => elapsed);
  const page = {
    goto: async (_url, options) => {
      attempts++;
      assert.equal(options.timeout, 45_000);
      elapsed += options.timeout;
      throw Object.assign(new Error("private-token"), { name: "TimeoutError" });
    },
    evaluate: async () => ({ state: "unknown" }),
  };
  patchPage(page);

  await assert.rejects(page.goto("https://www.xiaohongshu.com/"), (error) => {
    assert.match(error.message, /^REDNOTE_NAVIGATION_TIMEOUT:/);
    assert(!error.message.includes("private-token"));
    assert(error.message.includes('"navigation_attempts":2'));
    assert(error.message.includes('"navigation_elapsed_ms":90000'));
    return true;
  });
  assert.equal(attempts, 2);
  assert.equal(elapsed, 90_000);
});

test("diagnostics consume the same total navigation budget", async (t) => {
  let elapsed = 0;
  const timeouts = [];
  t.mock.method(performance, "now", () => elapsed);
  const page = {
    goto: async (_url, options) => {
      timeouts.push(options.timeout);
      elapsed += options.timeout;
      throw Object.assign(new Error("private"), { name: "TimeoutError" });
    },
    evaluate: async () => { elapsed += 500; return { state: "unknown" }; },
  };
  patchPage(page);

  await assert.rejects(page.goto("https://www.xiaohongshu.com/"), /REDNOTE_NAVIGATION_TIMEOUT/);
  assert.deepEqual(timeouts, [45_000, 44_500]);
  assert.equal(elapsed, 90_000);
});

test("an explicit shorter timeout is a total deadline, not doubled on recovery", async (t) => {
  let elapsed = 0;
  let attempts = 0;
  t.mock.method(performance, "now", () => elapsed);
  const page = {
    goto: async (_url, options) => {
      attempts++;
      assert.equal(options.timeout, 5000);
      elapsed += options.timeout;
      throw Object.assign(new Error("private"), { name: "TimeoutError" });
    },
  };
  patchPage(page);

  await assert.rejects(page.goto("https://www.xiaohongshu.com/", { timeout: 5000 }), /REDNOTE_NAVIGATION_TIMEOUT/);
  assert.equal(attempts, 1);
  assert.equal(elapsed, 5000);
});

test("long or disabled caller timeouts cannot bypass the navigation budget", async (t) => {
  for (const timeout of [120_000, 0]) {
    let elapsed = 0;
    let attempts = 0;
    t.mock.method(performance, "now", () => elapsed);
    const page = {
      goto: async (_url, options) => {
        attempts++;
        elapsed += options.timeout;
        throw Object.assign(new Error("private"), { name: "TimeoutError" });
      },
      evaluate: async () => ({ state: "unknown" }),
    };
    patchPage(page);
    await assert.rejects(page.goto("https://www.xiaohongshu.com/", { timeout }), /REDNOTE_NAVIGATION_TIMEOUT/);
    assert.equal(attempts, 2);
    assert.equal(elapsed, 90_000);
    t.mock.restoreAll();
  }
});

test("timeout recovery stops for visible login and security challenges", async () => {
  for (const [state, code] of [["login", "REDNOTE_AUTH_REQUIRED"], ["restricted", "REDNOTE_ACCESS_RESTRICTED"]]) {
    let attempts = 0;
    const page = {
      goto: async () => { attempts++; throw Object.assign(new Error("private"), { name: "TimeoutError" }); },
      evaluate: async () => ({ state }),
    };
    patchPage(page);
    await assert.rejects(page.goto("https://www.xiaohongshu.com/"), new RegExp(code));
    assert.equal(attempts, 1);
  }
});

test("cancellation and a closed page are never recovered by another navigation", async () => {
  for (const [name, message, closed] of [
    ["AbortError", "cancelled", false], ["Error", "net::ERR_ABORTED", false], ["TimeoutError", "closed", true],
  ]) {
    let attempts = 0;
    const originalError = Object.assign(new Error(message), { name });
    const page = {
      goto: async () => { attempts++; throw originalError; },
      isClosed: () => closed,
    };
    patchPage(page);
    await assert.rejects(page.goto("https://www.xiaohongshu.com/"), (error) => error === originalError);
    assert.equal(attempts, 1);
  }
});

test("a page closed during inspection cannot start a recovery", async () => {
  let closed = false;
  let attempts = 0;
  const page = {
    goto: async () => { attempts++; throw Object.assign(new Error("closed"), { name: "TimeoutError" }); },
    evaluate: async () => { closed = true; return { state: "unknown" }; },
    isClosed: () => closed,
  };
  patchPage(page);
  await assert.rejects(page.goto("https://www.xiaohongshu.com/"), { name: "TimeoutError" });
  assert.equal(attempts, 1);
});

test("search preserves exhausted homepage navigation timeout classification", async () => {
  let attempts = 0;
  const page = {
    url: () => "about:blank",
    goto: async () => { attempts++; throw Object.assign(new Error("private"), { name: "TimeoutError" }); },
    evaluate: async () => ({ state: "unknown" }),
  };
  patchPage(page);
  await assert.rejects(page.goto("https://www.xiaohongshu.com/search_result?keyword=travel"), /REDNOTE_NAVIGATION_TIMEOUT/);
  assert.equal(attempts, 2);
});

test("navigation recovery never retries login, challenges, or unrelated errors", async () => {
  for (const [state, message, expected] of [
    ["login", "net::ERR_CONNECTION_RESET", "REDNOTE_AUTH_REQUIRED"],
    ["restricted", "net::ERR_CONNECTION_RESET", "REDNOTE_ACCESS_RESTRICTED"],
    ["unknown", "TimeoutError", "TimeoutError"],
  ]) {
    let attempts = 0;
    const page = {
      goto: async () => { attempts++; throw new Error(message); },
      evaluate: async () => ({ state }),
    };
    patchPage(page);
    await assert.rejects(page.goto("https://www.xiaohongshu.com/"), new RegExp(expected));
    assert.equal(attempts, 1);
  }
});

test("note cover evaluation re-resolves the card instead of using a detached handle", async () => {
  let reevaluated = false;
  const element = { $eval: async () => { throw new Error("detached handle"); } };
  const page = {
    goto: async () => {}, $$: async () => [element],
    locator: (selector) => {
      assert.equal(selector, ".feeds-container .note-item");
      return { nth: (index) => {
        assert.equal(index, 0);
        return { locator: (child) => {
          assert.equal(child, "a.cover.mask");
          return { evaluate: async () => { reevaluated = true; return "clicked"; } };
        } };
      } };
    },
  };
  patchPage(page);
  const cards = await page.$$(".feeds-container .note-item");
  assert.equal(await cards[0].$eval("a.cover.mask.ld", (node) => node.click()), "clicked");
  assert.equal(reevaluated, true);
});

test("Chromium pages created by the RedNote MCP receive the navigation patch", async () => {
  const calls = [];
  const page = { goto: async (...args) => (calls.push(args), "loaded") };
  const launchOptions = [];
  const chromium = { launch: async (options) => (launchOptions.push(options), { newPage: async () => page }) };
  patchChromium(chromium);
  const browser = await chromium.launch();
  const patchedPage = await browser.newPage();
  await patchedPage.goto("https://www.xiaohongshu.com/");

  assert.equal(calls[0][1].waitUntil, "domcontentloaded");
  assert.equal(calls[0][1].timeout, 45_000);
  const expectedOptions = { channel: "msedge", args: ["--no-proxy-server"] };
  assert.deepEqual(launchOptions, [expectedOptions]);
});

test("automated RedNote runs headless only when explicitly configured", async () => {
  const original = process.env.REDNOTE_HEADLESS;
  const options = [];
  const chromium = { launch: async (value) => (options.push(value), { newPage: async () => ({ goto: async () => {} }) }) };
  try {
    process.env.REDNOTE_HEADLESS = "1";
    patchChromium(chromium);
    await chromium.launch({ headless: false });
    assert.equal(options[0].headless, true);
    delete process.env.REDNOTE_HEADLESS;
    await chromium.launch({ headless: false });
    assert.equal(options[1].headless, false);
  } finally {
    if (original === undefined) delete process.env.REDNOTE_HEADLESS;
    else process.env.REDNOTE_HEADLESS = original;
  }
});

test("only the upstream RedNote logger is silenced to protect MCP messages", () => {
  const rednote = { default: { silent: false } };
  const unrelated = { default: { silent: false } };
  silenceUpstreamLogger("C:\\cache\\rednote-mcp\\dist\\utils\\logger.js", rednote);
  silenceUpstreamLogger("C:\\cache\\other\\dist\\utils\\logger.js", unrelated);
  assert.equal(rednote.default.silent, true);
  assert.equal(unrelated.default.silent, false);
});

test("RedNote result container can load for 90 seconds without re-navigation", async () => {
  const calls = [];
  const page = {
    goto: async (...args) => (calls.push(["goto", ...args]), "loaded"),
    waitForSelector: async (...args) => (calls.push(["wait", ...args]), "found"),
  };
  patchPage(page);
  await page.goto("https://www.xiaohongshu.com/search_result");
  await page.waitForSelector(".feeds-container", { timeout: 30_000 });

  assert.equal(calls.filter((call) => call[0] === "goto").length, 1);
  assert.equal(calls[1][2].timeout, 90_000);
});

test("readable note text does not have to wait for media resources", async () => {
  const calls = [];
  const page = patchPage({
    goto: async () => null,
    url: () => "https://www.xiaohongshu.com/explore/0123456789abcdef01234564",
    waitForSelector: async (selector, options) => {
      calls.push([selector, options]);
      if (selector === ".media-container") throw Object.assign(new Error("Media did not load"), { name: "TimeoutError" });
      return "found";
    },
  });
  await page.waitForSelector(".note-container");
  assert.equal(await page.waitForSelector(".media-container"), "found");
  assert.match(calls[1][0], /\.note-container \.note-scroller \.note-content \.note-text/);
  assert(calls.every(([, options]) => options.timeout === 15_000));
});

test("missing note content classifies barriers and preserves candidate-specific failures safely", async () => {
  for (const [state, code] of [["ready", "REDNOTE_DETAIL_UNAVAILABLE"], ["unknown", "REDNOTE_AUTH_UNCONFIRMED"],
    ["login", "REDNOTE_AUTH_REQUIRED"], ["restricted", "REDNOTE_ACCESS_RESTRICTED"], ["ip_risk", "REDNOTE_IP_RISK"]]) {
    for (const selector of [".note-container", ".media-container"]) {
      const page = patchPage({
        goto: async () => null,
        url: () => "https://www.xiaohongshu.com/explore/0123456789abcdef01234564",
        waitForSelector: async () => { throw Object.assign(new Error("private page data"), { name: "TimeoutError" }); },
        evaluate: async () => ({ state, logged_in: state === "ready" }),
      });
      await assert.rejects(page.waitForSelector(selector), (error) => {
        assert(error.message.startsWith(code + ":"));
        assert(!error.message.includes("private page data"));
        return true;
      });
    }
  }
});

test("note redirects retain bounded detail classification and reset on unrelated navigation", async () => {
  for (const [path, state, code] of [
    ["/login", "login", "REDNOTE_AUTH_REQUIRED"],
    ["/website-login/error", "ip_risk", "REDNOTE_IP_RISK"],
    ["/404", "ready", "REDNOTE_DETAIL_UNAVAILABLE"],
    ["/404", "unknown", "REDNOTE_AUTH_UNCONFIRMED"],
    ["/404", "restricted", "REDNOTE_ACCESS_RESTRICTED"],
  ]) {
    let current = "https://www.xiaohongshu.com/explore";
    const waits = [];
    const page = patchPage({
      goto: async () => { current = `https://www.xiaohongshu.com${path}`; return null; },
      url: () => current,
      evaluate: async () => ({ state, logged_in: state === "ready" }),
      waitForSelector: async (_selector, options) => {
        waits.push(options?.timeout);
        throw Object.assign(new Error("private upstream URL"), { name: "TimeoutError" });
      },
    });
    await page.goto("https://www.xiaohongshu.com/explore/0123456789abcdef01234564");
    await assert.rejects(page.waitForSelector(".note-container"), (error) => error.message.startsWith(`${code}:`));
    assert.equal(waits[0], 15_000);
    await page.goto("https://example.com/");
    await assert.rejects(page.waitForSelector(".note-container"), /private upstream URL/);
    assert.equal(waits[1], undefined);
  }
});

test("note waits preserve shorter caller deadlines and never recover cancellation", async () => {
  const calls = [];
  const cancelled = Object.assign(new Error("cancelled"), { name: "AbortError" });
  const page = patchPage({
    goto: async () => null,
    url: () => "https://www.xiaohongshu.com/explore/0123456789abcdef01234564",
    waitForSelector: async (selector, options) => {
      calls.push([selector, options]);
      if (selector.startsWith(".media-container")) throw cancelled;
      return "found";
    },
  });
  await page.waitForSelector(".note-container", { timeout: 500 });
  assert.equal(calls[0][1].timeout, 500);
  await assert.rejects(page.waitForSelector(".media-container"), (error) => error === cancelled);
  assert.equal(calls.length, 2);
});

test("RedNote classifies a missing result container without exposing page content", async () => {
  const page = {
    goto: async () => "loaded",
    waitForSelector: async () => {
      const error = new Error("selector timeout with private page data");
      error.name = "TimeoutError";
      throw error;
    },
    evaluate: async () => ({ state: "ready", logged_in: true }),
  };
  patchPage(page);
  await page.goto("https://www.xiaohongshu.com/search_result");

  await assert.rejects(
    page.waitForSelector(".feeds-container"),
    (error) => error.message.startsWith("REDNOTE_RESULTS_UNAVAILABLE:")
      && error.message.includes('"logged_in":true') && !error.message.includes("private page data"),
  );
});

test("RedNote maps search result timeout to access or login state when visible", async () => {
  for (const [state, code] of [["restricted", "REDNOTE_ACCESS_RESTRICTED"], ["login", "REDNOTE_AUTH_REQUIRED"]]) {
    const page = {
      goto: async () => "loaded",
      waitForSelector: async () => {
        const error = new Error("selector timeout");
        error.name = "TimeoutError";
        throw error;
      },
      evaluate: async () => ({ state }),
    };
    patchPage(page);
    await page.goto("https://www.xiaohongshu.com/search_result");
    await assert.rejects(page.waitForSelector(".feeds-container"), new RegExp(code));
  }
});

test("RedNote removes browser proxy and preserves launch configuration", async () => {
  const launchOptions = [];
  const chromium = {
    launch: async (options) => (
      launchOptions.push(options),
      { newPage: async () => ({ goto: async () => "loaded" }) }
    ),
  };
  patchChromium(chromium);
  await chromium.launch({
    headless: true,
    channel: "chrome",
    proxy: { server: "http://custom-proxy:8080" },
  });

  assert.deepEqual(launchOptions, [{
    headless: true,
    channel: "chrome",
    args: ["--no-proxy-server"],
  }]);
});

test("RedNote waits for a hydrated user entry before the upstream login check", async () => {
  const calls = [];
  const page = {
    goto: async () => "loaded",
    waitForFunction: async (_fn, _arg, options) => calls.push(options),
    evaluate: async () => ({ state: "ready", logged_in: true }),
  };
  patchPage(page);
  assert.equal(await page.goto("https://www.xiaohongshu.com/"), "loaded");
  assert.deepEqual(calls, [{ timeout: 15_000 }]);
  await page.goto("https://www.xiaohongshu.com/search_result");
  assert.equal(calls.length, 1);
});

for (const [state, code] of [["login", "REDNOTE_AUTH_REQUIRED"], ["restricted", "REDNOTE_ACCESS_RESTRICTED"]]) {
  test(`RedNote reports ${state} without claiming successful authentication`, async () => {
    const page = { goto: async () => "loaded", waitForFunction: async () => {}, evaluate: async () => ({ state }) };
    patchPage(page);
    await assert.rejects(page.goto("https://www.xiaohongshu.com/"), new RegExp(code));
  });
}

test("RedNote hydration timeout remains unknown rather than expired credentials", async () => {
  const page = {
    goto: async () => "loaded",
    waitForFunction: async () => { const error = new Error("timeout"); error.name = "TimeoutError"; throw error; },
    evaluate: async () => ({ state: "ready" }),
  };
  patchPage(page);
  await assert.rejects(page.goto("https://www.xiaohongshu.com/"), /REDNOTE_AUTH_UNCONFIRMED/);
});

function inspectFixture({ body = "", cards = 0, feeds = [], login = [], challenges = [], loggedIn = true, waitFor } = {}) {
  const element = (text, shown = true, inCard = false) => ({
    textContent: text, innerText: text, shown,
    closest: (selector) => selector === ".note-item" && inCard ? {} : null,
    getBoundingClientRect: () => ({ width: shown ? 100 : 0, height: shown ? 30 : 0 }),
  });
  const context = {
    document: { body: { innerText: body }, querySelectorAll: (selector) => {
      if (selector === ".note-item") return Array.from({ length: cards }, () => element("安全验证攻略"));
      if (selector.includes(".login-container")) return login.map(([text, shown]) => element(text, shown));
      if (selector.includes(".user.side-bar")) return loggedIn ? [element("我")] : [];
      if (selector.includes('[role="dialog"]')) return challenges.map(([text, shown, inCard]) => element(text, shown, inCard));
      return [];
    } },
    getComputedStyle: (node) => ({ display: node.shown ? "block" : "none", visibility: "visible", opacity: "1" }),
    window: { __INITIAL_STATE__: { search: { feeds: { value: feeds } } } },
    location: { hostname: "www.xiaohongshu.com", pathname: "/search_result", search: "?xsec_token" + "=private-token" },
  };
  return vm.runInNewContext(`(${inspectRednotePage.toString()})(${JSON.stringify({ waitFor })})`, context);
}

test("note text and hidden overlays cannot classify a working search as restricted", () => {
  const snapshot = inspectFixture({ body: "安全验证与IP风险的笔记", cards: 2,
    login: [["登录", false]], challenges: [["安全验证", false], ["安全验证", true, true]] });
  assert.equal(snapshot.state, "results");
  assert.equal(snapshot.card_count, 2);
  assert.equal(snapshot.challenge_visible, false);
  assert.equal(JSON.stringify(snapshot).includes("private-token"), false);
});

test("visible challenge takes precedence over results behind the modal", () => {
  const snapshot = inspectFixture({ cards: 2, challenges: [["请完成安全验证", true]] });
  assert.equal(snapshot.state, "restricted");
  assert.equal(snapshot.challenge_visible, true);
});

test("a short access barrier and a visible login modal remain distinct", () => {
  assert.equal(inspectFixture({ body: "访问频繁，请稍后重试", loggedIn: false }).state, "restricted");
  assert.equal(inspectFixture({ login: [["登录", true]] }).state, "login");
  assert.equal(inspectFixture({ body: "这篇笔记介绍安全验证", loggedIn: false }).state, "unknown");
});

test("hydrated search data is reported when the old card selector is absent", () => {
  const snapshot = inspectFixture({ feeds: [{ id: "private-id" }] });
  assert.equal(snapshot.state, "results");
  assert.equal(snapshot.initial_feed_count, 1);
  assert.equal(JSON.stringify(snapshot).includes("private-id"), false);
});

test("public cards alone cannot satisfy the authenticated homepage gate", () => {
  assert.equal(inspectFixture({ cards: 2, loggedIn: false, waitFor: "auth" }), false);
  assert.equal(inspectFixture({ cards: 2, loggedIn: true, waitFor: "auth" }).logged_in, true);
});

test("a sidebar disappearing after hydration cannot be reported as authenticated", async () => {
  const page = { goto: async () => "loaded", waitForFunction: async () => {},
    evaluate: async () => ({ state: "results", logged_in: false, card_count: 2 }) };
  patchPage(page);
  await assert.rejects(page.goto("https://www.xiaohongshu.com/"), /REDNOTE_AUTH_UNCONFIRMED/);
});

test("pinned upstream card extraction uses the cover selector without the obsolete ld class", async () => {
  const calls = [];
  const element = { $eval: async (...args) => { calls.push(args); return "clicked"; } };
  const page = { goto: async () => {}, $$: async () => [element] };
  patchPage(page);
  const cards = await page.$$(".feeds-container .note-item");
  const click = () => "click";
  assert.equal(await cards[0].$eval("a.cover.mask.ld", click), "clicked");
  assert.equal(calls[0][0], "a.cover.mask");
  assert.equal(calls[0][1], click);
  assert.equal(calls.length, 1);
});

test("overseas redirect is rolled back to the domestic site once", async () => {
  const visited = [];
  const page = {
    goto: async (target) => { visited.push(String(target)); return "loaded"; },
    url: () => "https://www.rednote.com/",
    evaluate: async () => ({ state: "results", logged_in: false, card_count: 18 }),
  };
  patchPage(page);

  await assert.rejects(page.goto("https://www.xiaohongshu.com/"), /REDNOTE_REGION_REDIRECT/);
  assert.equal(visited.length, 2);
  assert.match(visited[1], /www\.xiaohongshu\.com/);
});

test("a transient redirect recovers on the domestic site without failing", async () => {
  let calls = 0;
  const page = {
    goto: async () => { calls += 1; return "loaded"; },
    url: () => (calls >= 2 ? "https://www.xiaohongshu.com/explore" : "https://www.rednote.com/"),
    evaluate: async () => ({ state: "results", logged_in: true, card_count: 30 }),
  };
  patchPage(page);

  await page.goto("https://www.xiaohongshu.com/");
  assert.equal(page.rednoteNavigation.navigation_state, "recovered_domestic");
});
