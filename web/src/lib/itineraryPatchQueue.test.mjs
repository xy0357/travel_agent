import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { Script } from "node:vm";
import { createItineraryPatchCoordinator } from "./itineraryPatchQueue.ts";

function makeItinerary(title = "初始行程", desc0 = "初始备注0", desc1 = "初始备注1") {
  return {
    title,
    destination: "杭州",
    dateRange: "2026-11-01 — 2026-11-02",
    travelers: 2,
    budget: 3000,
    estimatedCost: 1500,
    budgetBreakdown: [],
    summary: "测试摘要",
    transport: [],
    days: [
      {
        date: "2026-11-01",
        label: "第 1 天",
        weather: "晴",
        temperature: "15–22°C",
        source: { kind: "tool", label: "气象" },
        items: [
          { title: "西湖", description: desc0, source: { kind: "tool", label: "高德" } },
          { title: "灵隐寺", description: desc1, source: { kind: "tool", label: "高德" } },
        ],
      },
    ],
    unconfirmed: [],
    sources: [],
  };
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test("patchItinerary edits serialize strictly and never let an earlier response clobber newer optimistic state", async () => {
  let current = makeItinerary("原标题", "原备注0", "原备注1");
  const calls = [];
  const d1 = deferred();
  const d2 = deferred();
  const toasts = [];

  const coordinator = createItineraryPatchCoordinator({
    patchItinerary: async (runId, patch) => {
      calls.push({ runId, patch });
      return calls.length === 1 ? d1.promise : d2.promise;
    },
    normalizeItinerary: (raw) => raw,
    getItinerary: () => current,
    setItinerary: (updater) => {
      current = updater(current);
    },
    onSuccess: (title) => toasts.push({ ok: true, title }),
    onError: (title) => toasts.push({ ok: false, title }),
  });

  const p1 = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (it) => ({ ...it, title: "新标题1" }),
    patch: { title: "新标题1" },
  });
  const p2 = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (it) => ({
      ...it,
      days: it.days.map((d, di) =>
        di === 0
          ? { ...d, items: d.items.map((item, ii) => (ii === 0 ? { ...item, description: "新备注0" } : item)) }
          : d,
      ),
    }),
    patch: { item_updates: [{ day_index: 0, item_index: 0, tips: "新备注0" }] },
  });

  // Second request must stay queued until the first finishes.
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(calls.length, 1);
  assert.equal(current.title, "新标题1");
  assert.equal(current.days[0].items[0].description, "新备注0");

  // Resolve first request with server snapshot that still has old description.
  d1.resolve(makeItinerary("新标题1-规范化", "原备注0", "原备注1"));
  await Promise.resolve();
  await Promise.resolve();
  await new Promise((r) => setTimeout(r, 0));

  // Newer optimistic item description must NOT be clobbered by first response!
  assert.equal(calls.length, 2);
  assert.equal(current.title, "新标题1-规范化");
  assert.equal(current.days[0].items[0].description, "新备注0");

  d2.resolve(makeItinerary("新标题1-规范化", "新备注0", "原备注1"));
  await Promise.all([p1, p2]);

  assert.equal(current.title, "新标题1-规范化");
  assert.equal(current.days[0].items[0].description, "新备注0");
  assert.equal(toasts.filter((t) => t.ok).length, 2);
});

test("failed title patch rolls back only title while preserving concurrent item description edit", async () => {
  let current = makeItinerary("原标题", "原备注0", "原备注1");
  const d1 = deferred();
  const d2 = deferred();
  let idx = 0;

  const coordinator = createItineraryPatchCoordinator({
    patchItinerary: async () => (++idx === 1 ? d1.promise : d2.promise),
    normalizeItinerary: (raw) => raw,
    getItinerary: () => current,
    setItinerary: (updater) => {
      current = updater(current);
    },
  });

  const p1 = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (it) => ({ ...it, title: "失败标题" }),
    patch: { title: "失败标题" },
  });
  const p2 = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (it) => ({
      ...it,
      days: it.days.map((d, di) =>
        di === 0
          ? { ...d, items: d.items.map((item, ii) => (ii === 0 ? { ...item, description: "保留备注0" } : item)) }
          : d,
      ),
    }),
    patch: { item_updates: [{ day_index: 0, item_index: 0, tips: "保留备注0" }] },
  });

  d1.reject(new Error("500"));
  await new Promise((r) => setTimeout(r, 0));

  // Only title rolled back; description stays optimistic!
  assert.equal(current.title, "原标题");
  assert.equal(current.days[0].items[0].description, "保留备注0");

  d2.resolve(makeItinerary("原标题", "保留备注0", "原备注1"));
  await Promise.all([p1, p2]);
  assert.equal(current.title, "原标题");
  assert.equal(current.days[0].items[0].description, "保留备注0");
});

test("failed item patch rolls back only that item while preserving earlier committed title and other items", async () => {
  let current = makeItinerary("原标题", "原备注0", "原备注1");
  const d1 = deferred();
  const d2 = deferred();
  let idx = 0;

  const coordinator = createItineraryPatchCoordinator({
    patchItinerary: async () => (++idx === 1 ? d1.promise : d2.promise),
    normalizeItinerary: (raw) => raw,
    getItinerary: () => current,
    setItinerary: (updater) => {
      current = updater(current);
    },
  });

  const p1 = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (it) => ({ ...it, title: "已保存标题" }),
    patch: { title: "已保存标题" },
  });
  const p2 = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (it) => ({
      ...it,
      days: it.days.map((d, di) =>
        di === 0
          ? { ...d, items: d.items.map((item, ii) => (ii === 1 ? { ...item, description: "失败备注1" } : item)) }
          : d,
      ),
    }),
    patch: { item_updates: [{ day_index: 0, item_index: 1, tips: "失败备注1" }] },
  });

  d1.resolve(makeItinerary("已保存标题", "原备注0", "原备注1"));
  await new Promise((r) => setTimeout(r, 0));
  d2.reject(new Error("400"));
  await Promise.all([p1, p2]);

  assert.equal(current.title, "已保存标题");
  assert.equal(current.days[0].items[0].description, "原备注0");
  assert.equal(current.days[0].items[1].description, "原备注1");
});

test("two consecutive failed edits to the same field restore original baseline rather than intermediate failed value", async () => {
  let current = makeItinerary("初始标题", "原备注0", "原备注1");
  const d1 = deferred();
  const d2 = deferred();
  let idx = 0;

  const coordinator = createItineraryPatchCoordinator({
    patchItinerary: async () => (++idx === 1 ? d1.promise : d2.promise),
    normalizeItinerary: (raw) => raw,
    getItinerary: () => current,
    setItinerary: (updater) => {
      current = updater(current);
    },
  });

  const p1 = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (it) => ({ ...it, title: "草稿1" }),
    patch: { title: "草稿1" },
  });
  const p2 = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (it) => ({ ...it, title: "草稿2" }),
    patch: { title: "草稿2" },
  });

  d1.reject(new Error("fail 1"));
  await new Promise((r) => setTimeout(r, 0));
  // Superseded edit must not clobber Draft 2 while Draft 2 is pending.
  assert.equal(current.title, "草稿2");

  d2.reject(new Error("fail 2"));
  await Promise.all([p1, p2]);
  assert.equal(current.title, "初始标题");
});

test("failed second title edit restores the title confirmed by the first save", async () => {
  let current = makeItinerary("初始标题");
  const secondSave = deferred();
  const coordinator = createItineraryPatchCoordinator({
    patchItinerary: async (_, patch) =>
      patch.title === "草稿1" ? makeItinerary("服务端确认标题") : secondSave.promise,
    normalizeItinerary: (raw) => raw,
    getItinerary: () => current,
    setItinerary: (updater) => {
      current = updater(current);
    },
  });

  const first = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (itinerary) => ({ ...itinerary, title: "草稿1" }),
    patch: { title: "草稿1" },
  });
  const second = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (itinerary) => ({ ...itinerary, title: "草稿2" }),
    patch: { title: "草稿2" },
  });

  await first;
  assert.equal(current.title, "草稿2");

  secondSave.reject(new Error("save failed"));
  await second;
  assert.equal(current.title, "服务端确认标题");
});

test("service worker v2 caches SPA shell routes only and never overwrites shell with credits.html", async () => {
  const swSource = readFileSync(new URL("../../public/sw.js", import.meta.url), "utf8");
  const listeners = new Map();
  const cacheStore = new Map();
  const fakeCache = {
    async addAll() {},
    async put(key, resp) {
      cacheStore.set(typeof key === "string" ? key : key.url, resp);
    },
    async match(req) {
      const key = typeof req === "string" ? req : req.url;
      return cacheStore.get(key);
    },
  };
  const context = {
    URL,
    Response: { error: () => ({ ok: false, status: 500, isError: true }) },
    caches: {
      async open(name) {
        assert.equal(name, "travel-agent-shell-v3");
        return fakeCache;
      },
      async keys() {
        return [];
      },
      async delete() {},
      async match(req) {
        const key = typeof req === "string" ? req : req.url;
        return cacheStore.get(key);
      },
    },
    fetch: async (req) => ({
      ok: true,
      status: 200,
      type: "basic",
      url: req.url,
      headers: {
        get: (name) =>
          name.toLowerCase() === "content-type"
            ? req.url.endsWith(".js")
              ? "application/javascript"
              : "text/html; charset=utf-8"
            : null,
      },
      clone() {
        return {
          ok: true,
          status: 200,
          type: "basic",
          url: req.url,
          headers: this.headers,
        };
      },
    }),
    self: {
      location: { origin: "http://127.0.0.1:5173" },
      addEventListener(type, fn) {
        listeners.set(type, fn);
      },
      skipWaiting: async () => {},
      clients: { claim: async () => {} },
    },
  };
  new Script(swSource).runInNewContext(context);

  const fetchListener = listeners.get("fetch");
  assert.ok(fetchListener);

  const pendingWaitUntil = [];
  const dispatchNav = async (path) => {
    let responsePromise;
    fetchListener({
      request: { method: "GET", mode: "navigate", url: `http://127.0.0.1:5173${path}` },
      respondWith(p) {
        responsePromise = p;
      },
      waitUntil(p) {
        pendingWaitUntil.push(Promise.resolve(p));
      },
    });
    const resp = await responsePromise;
    await Promise.all(pendingWaitUntil.splice(0));
    return resp;
  };

  await dispatchNav("/");
  assert.equal(cacheStore.get("/index.html")?.url, "http://127.0.0.1:5173/");
  assert.equal(cacheStore.get("/")?.url, "http://127.0.0.1:5173/");

  await dispatchNav("/images/destinations/credits.html");
  assert.equal(cacheStore.get("/index.html")?.url, "http://127.0.0.1:5173/");
  assert.equal(cacheStore.get("/")?.url, "http://127.0.0.1:5173/");
});

test("sw.js does not block navigation on sub-asset caching, prunes old assets, and survives cache.put quota failure", async () => {
  const swSource = readFileSync(new URL("../../public/sw.js", import.meta.url), "utf8");
  const listeners = new Map();
  const cacheStore = new Map([
    ["http://127.0.0.1:5173/assets/stale-hash.js", { url: "http://127.0.0.1:5173/assets/stale-hash.js" }],
  ]);
  const addDelay = deferred();
  const fakeCache = {
    async put(req, resp) {
      const key = typeof req === "string" ? req : req.url;
      if (String(key).includes("quota-fail")) {
        throw new Error("QuotaExceededError");
      }
      cacheStore.set(key, resp);
    },
    async add(url) {
      if (url === "/assets/app-new.js") {
        await addDelay.promise;
      }
      cacheStore.set(`http://127.0.0.1:5173${url}`, { url: `http://127.0.0.1:5173${url}` });
    },
    async match(req) {
      const key = typeof req === "string" ? req : req.url;
      return cacheStore.get(key) ?? cacheStore.get(`http://127.0.0.1:5173${key}`);
    },
    async keys() {
      return [...cacheStore.keys()]
        .filter((k) => k.startsWith("http://"))
        .map((url) => ({ url }));
    },
    async delete(req) {
      const key = typeof req === "string" ? req : req.url;
      cacheStore.delete(key);
    },
  };
  const context = {
    URL,
    Response: { error: () => ({ ok: false, status: 0, error: true }) },
    caches: {
      async open() {
        return fakeCache;
      },
      async keys() {
        return [];
      },
      async delete() {},
      async match(req) {
        return fakeCache.match(req);
      },
    },
    fetch: async (req) => {
      const html = '<meta name="travel-build-assets" content="/assets/app-new.js /assets/map-lazy.js"><script type="module" src="/assets/app-new.js"></script>';
      const contentType = req.url.endsWith(".js")
        ? "application/javascript; charset=utf-8"
        : "text/html; charset=utf-8";
      const headers = {
        get: (name) => (name.toLowerCase() === "content-type" ? contentType : null),
      };
      return {
        ok: true,
        status: 200,
        type: "basic",
        url: req.url,
        headers,
        clone() {
          return {
            ok: true,
            status: 200,
            type: "basic",
            url: req.url,
            headers,
            text: async () => html,
          };
        },
        text: async () => html,
      };
    },
    self: {
      location: { origin: "http://127.0.0.1:5173" },
      addEventListener(type, fn) {
        listeners.set(type, fn);
      },
      skipWaiting: async () => {},
      clients: { claim: async () => {} },
    },
  };
  new Script(swSource).runInNewContext(context);
  const fetchListener = listeners.get("fetch");
  assert.ok(fetchListener);

  const bgPromises = [];
  let navRespPromise;
  fetchListener({
    request: { method: "GET", mode: "navigate", url: "http://127.0.0.1:5173/" },
    respondWith(p) {
      navRespPromise = p;
    },
    waitUntil(p) {
      bgPromises.push(Promise.resolve(p));
    },
  });

  // Navigation resolves BEFORE delayed sub-asset precache finishes.
  const navResp = await navRespPromise;
  assert.equal(navResp.ok, true);
  addDelay.resolve();
  await Promise.all(bgPromises);
  assert.equal(cacheStore.has("http://127.0.0.1:5173/assets/app-new.js"), true);
  assert.equal(cacheStore.has("http://127.0.0.1:5173/assets/stale-hash.js"), false);

  // QuotaExceededError on static asset cache.put must still return the fetched 200 response.
  let assetRespPromise;
  fetchListener({
    request: { method: "GET", mode: "no-cors", url: "http://127.0.0.1:5173/assets/quota-fail.js" },
    respondWith(p) {
      assetRespPromise = p;
    },
    waitUntil() {},
  });
  const assetResp = await assetRespPromise;
  assert.equal(assetResp.ok, true);
  assert.equal(assetResp.status, 200);
});

test("Round 6 UI safety contracts: optional module.details, no updater closure flags, and IME guards", () => {
  const capSrc = readFileSync(new URL("../components/CapabilityStatusPanel.tsx", import.meta.url), "utf8");
  assert.match(capSrc, /module\.details\s*\?\?\s*\{\}/);
  assert.doesNotMatch(capSrc, /module\.details\./);

  const runActionsSrc = readFileSync(new URL("../features/workbench/runActions.ts", import.meta.url), "utf8");
  assert.doesNotMatch(runActionsSrc, /let\s+keptPriorItinerary/);
  assert.doesNotMatch(runActionsSrc, /let\s+resolvedFallbackText/);

  const dialogSrc = readFileSync(new URL("../components/WorkbenchDialog.tsx", import.meta.url), "utf8");
  const paletteSrc = readFileSync(new URL("../components/motion/CommandPalette.tsx", import.meta.url), "utf8");
  assert.match(dialogSrc, /isComposing[\s\S]*229/);
  assert.match(paletteSrc, /isComposing[\s\S]*229/);
});

test("Round 7: stale context suppresses rollback AND onError toast after run switch", async () => {
  let current = makeItinerary("原标题", "原备注0", "原备注1");
  const d1 = deferred();
  const errors = [];
  let activeRun = "run-1";

  const coordinator = createItineraryPatchCoordinator({
    patchItinerary: async () => d1.promise,
    normalizeItinerary: (raw) => raw,
    getItinerary: () => current,
    setItinerary: (updater) => {
      current = updater(current);
    },
    isStaleContext: (runId) => runId !== activeRun,
    onError: (title, detail) => errors.push({ title, detail }),
  });

  const p1 = coordinator.enqueue({
    runId: "run-1",
    isOffline: false,
    updater: (it) => ({ ...it, title: "切换前草稿" }),
    patch: { title: "切换前草稿" },
  });

  // Yield until queued patchItinerary call starts awaiting d1.promise before switching run & rejecting.
  await new Promise((r) => setTimeout(r, 0));
  activeRun = "run-2";
  current = makeItinerary("另一个行程", "x", "y");
  d1.reject(new Error("409 conflict"));
  await p1;

  assert.equal(current.title, "另一个行程");
  assert.equal(errors.length, 0);
});

test("Round 7 UI regression contracts: IME, drag-click, synthetic run_end, offline gating, flightQuotes", () => {
  const apiSrc = readFileSync(new URL("./api.ts", import.meta.url), "utf8");
  assert.match(apiSrc, /isSyntheticEnd\s*=\s*projected\.kind\s*===\s*"run_end"\s*&&\s*Boolean\(raw\.synthetic\)/);

  const inlineSrc = readFileSync(new URL("../components/motion/InlineEditable.tsx", import.meta.url), "utf8");
  const prepSrc = readFileSync(new URL("../components/TripPreparation.tsx", import.meta.url), "utf8");
  assert.match(inlineSrc, /isComposing[\s\S]*229/);
  assert.match(prepSrc, /isComposing[\s\S]*229/);

  const gallerySrc = readFileSync(new URL("../components/motion/DraggableGallery.tsx", import.meta.url), "utf8");
  assert.match(gallerySrc, /suppressNextClickRef/);

  const flightSrc = readFileSync(new URL("../components/FlightQuotes.tsx", import.meta.url), "utf8");
  assert.match(flightSrc, /if\s*\(isOffline\)\s*\{/);

  const partsSrc = readFileSync(new URL("../components/ConversationParts.tsx", import.meta.url), "utf8");
  assert.match(partsSrc, /safeMs\s*=\s*Math\.max\(0,\s*ms\)/);

  const effectsSrc = readFileSync(new URL("../features/workbench/useWorkbenchEffects.ts", import.meta.url), "utf8");
  assert.match(effectsSrc, /\[role="dialog"\]\[aria-modal="true"\]/);
});

test("sw.js rejects 200 text/html static fallback caching and non-HTML shell overwrites", async () => {
  const swSource = readFileSync(new URL("../../public/sw.js", import.meta.url), "utf8");
  const listeners = new Map();
  const cacheStore = new Map();
  const fakeCache = {
    async put(key, resp) {
      cacheStore.set(typeof key === "string" ? key : key.url, resp);
    },
    async match() {
      return undefined;
    },
    async keys() {
      return [];
    },
    async delete() {},
  };
  const context = {
    URL,
    Response: { error: () => ({ ok: false, status: 500, isError: true }) },
    caches: {
      async open() {
        return fakeCache;
      },
      async keys() {
        return [];
      },
      async delete() {},
      async match() {
        return undefined;
      },
    },
    fetch: async (req) => {
      if (req.url.endsWith("/assets/missing.js")) {
        const headers = { get: (h) => (h.toLowerCase() === "content-type" ? "text/html; charset=utf-8" : null) };
        return { ok: true, status: 200, type: "basic", url: req.url, headers, clone: () => ({ ok: true, status: 200, type: "basic", url: req.url, headers }) };
      }
      const headers = { get: (h) => (h.toLowerCase() === "content-type" ? "application/json" : null) };
      return { ok: true, status: 200, type: "basic", url: req.url, headers, clone: () => ({ ok: true, status: 200, type: "basic", url: req.url, headers, text: async () => "{}" }) };
    },
    self: {
      location: { origin: "http://127.0.0.1:5173" },
      addEventListener(type, fn) {
        listeners.set(type, fn);
      },
      skipWaiting: async () => {},
      clients: { claim: async () => {} },
    },
  };
  new Script(swSource).runInNewContext(context);
  const fetchListener = listeners.get("fetch");

  const waits = [];
  let assetPromise;
  fetchListener({
    request: { method: "GET", mode: "no-cors", url: "http://127.0.0.1:5173/assets/missing.js" },
    respondWith(p) {
      assetPromise = p;
    },
    waitUntil(p) {
      waits.push(Promise.resolve(p));
    },
  });
  await assetPromise;
  await Promise.all(waits.splice(0));
  assert.equal(cacheStore.has("http://127.0.0.1:5173/assets/missing.js"), false);

  let navPromise;
  fetchListener({
    request: { method: "GET", mode: "navigate", url: "http://127.0.0.1:5173/" },
    respondWith(p) {
      navPromise = p;
    },
    waitUntil(p) {
      waits.push(Promise.resolve(p));
    },
  });
  await navPromise;
  await Promise.all(waits.splice(0));
  assert.equal(cacheStore.has("/"), false);
  assert.equal(cacheStore.has("/index.html"), false);
});

test("Round 8 UI regression contracts: itineraryStatus decoupling, MemberMessages tool_result, Ctrl+K & probeSeq", () => {
  const typesSrc = readFileSync(new URL("../types.ts", import.meta.url), "utf8");
  assert.match(typesSrc, /itineraryStatus\?:\s*RunStatus\s*\|\s*null;/);

  const histSrc = readFileSync(new URL("../features/workbench/historyActions.ts", import.meta.url), "utf8");
  assert.match(histSrc, /if\s*\(!runId\s*\|\|\s*!isLive\s*\|\|\s*isOffline\)\s*return;/);
  assert.match(histSrc, /itineraryStatus:\s*itinerary\s*\?\s*itineraryStatus\s*:\s*null/);

  const effectsSrc = readFileSync(new URL("../features/workbench/useWorkbenchEffects.ts", import.meta.url), "utf8");
  assert.match(effectsSrc, /payload\.itineraryStatus\s*\?\?\s*runStatus/);
  assert.match(effectsSrc, /command-palette-dialog/);

  const memberSrc = readFileSync(new URL("../components/MemberMessagesDialog.tsx", import.meta.url), "utf8");
  assert.match(memberSrc, /ev\.kind\s*===\s*"tool_result"\s*&&\s*!ev\.toolCard/);

  const runtimeSrc = readFileSync(new URL("../components/RuntimeConfigPanel.tsx", import.meta.url), "utf8");
  assert.match(runtimeSrc, /probeSeqRef/);
});
