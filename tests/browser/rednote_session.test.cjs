"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { lockProfile, persistentBrowser, closePersistentBrowsers } = require("../../scripts/rednote/rednote_session.cjs");

function fixture(t, existing = []) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "rednote-session-test-"));
  const state = { launches: 0, closes: 0, cookies: existing, imports: 0, pageCloses: 0 };
  const page = { goto: async () => "loaded", close: async () => { state.pageCloses += 1; } };
  const context = {
    pages: () => [page], cookies: async () => state.cookies,
    addCookies: async (value) => { state.cookies = value; state.imports += 1; },
    close: async () => { state.closes += 1; },
  };
  const chromium = { launchPersistentContext: async () => { state.launches += 1; return context; } };
  t.after(async () => { await closePersistentBrowsers(); fs.rmSync(dir, { recursive: true, force: true }); });
  return { state, page, context, chromium, profile: path.join(dir, "edge") };
}

test("successive tools lease one browser page and retain refreshed cookies", async (t) => {
  const f = fixture(t);
  const browser = await persistentBrowser(f.chromium, f.profile, {});
  const first = await browser.newPage();
  await first.context().addCookies([{ name: "session", value: "old-test-value" }]);
  f.state.cookies = [{ name: "session", value: "refreshed-test-value" }];
  await first.close(); await browser.close();
  const second = await (await persistentBrowser(f.chromium, f.profile, {})).newPage();
  await second.context().addCookies([{ name: "session", value: "old-test-value" }]);
  assert.equal(first, second);
  assert.equal(f.state.launches, 1);
  assert.equal(f.state.closes, 0);
  assert.equal(f.state.pageCloses, 0);
  assert.equal(f.state.imports, 1);
  assert.equal(f.state.cookies[0].value, "refreshed-test-value");
});

test("a populated persistent profile is never overwritten by an older cookie snapshot", async (t) => {
  const f = fixture(t, [{ name: "session", value: "profile-value" }]);
  const page = await (await persistentBrowser(f.chromium, f.profile, {})).newPage();
  await page.context().addCookies([{ name: "session", value: "older-file-value" }]);
  assert.equal(f.state.imports, 0);
  assert.equal(f.state.cookies[0].value, "profile-value");
});

test("search borrows the shared browser without reopening its profile or closing other tabs", async (t) => {
  const f = fixture(t, [{ name: "session", value: "shared-login" }]);
  let connections = 0;
  f.context.newPage = async () => f.page;
  f.chromium.connectOverCDP = async (endpoint) => {
    assert.equal(endpoint, "http://127.0.0.1:9223");
    connections += 1;
    return { contexts: () => [f.context] };
  };
  const browser = await persistentBrowser(f.chromium, f.profile, { cdpEndpoint: "http://127.0.0.1:9223" });
  const page = await browser.newPage();
  await page.context().addCookies([{ name: "session", value: "older-login" }]);
  await page.close();
  await browser.close();
  await closePersistentBrowsers();
  assert.equal(connections, 1);
  assert.equal(f.state.launches, 0);
  assert.equal(f.state.closes, 0);
  assert.equal(f.state.imports, 0);
  assert.equal(f.state.pageCloses, 1);
});

test("shared browser accepts only local endpoints and reports a disconnected browser", async (t) => {
  const f = fixture(t);
  await assert.rejects(persistentBrowser(f.chromium, f.profile, { cdpEndpoint: "https://example.test" }), /REDNOTE_CDP_INVALID/);
  f.chromium.connectOverCDP = async () => { throw new Error("internal connection detail"); };
  await assert.rejects(persistentBrowser(f.chromium, f.profile, { cdpEndpoint: "http://127.0.0.1:9223" }), /REDNOTE_SHARED_BROWSER_UNAVAILABLE/);
  assert.equal(f.state.launches, 0);
});

test("a disconnected shared browser is reconnected once using the original cache key", async (t) => {
  const { EventEmitter } = require("node:events");
  const f = fixture(t);
  const connections = [];
  f.context.newPage = async () => f.page;
  f.chromium.connectOverCDP = async () => {
    const connection = new EventEmitter();
    connection.contexts = () => [f.context];
    connections.push(connection);
    return connection;
  };
  const options = { cdpEndpoint: "http://127.0.0.1:9223" };
  const first = await persistentBrowser(f.chromium, f.profile, options);
  connections[0].emit("disconnected");
  const second = await persistentBrowser(f.chromium, f.profile, options);
  assert.notEqual(first, second);
  assert.equal(await persistentBrowser(f.chromium, f.profile, options), second);
  assert.equal(connections.length, 2);
});

test("concurrent page use and a second process cannot open another browser", async (t) => {
  const f = fixture(t);
  const browser = await persistentBrowser(f.chromium, f.profile, {});
  await browser.newPage();
  await assert.rejects(browser.newPage(), /REDNOTE_SESSION_BUSY/);
  const helper = path.resolve(__dirname, "../../scripts/rednote/rednote_session.cjs");
  const result = spawnSync(process.execPath, ["-e", `try { require(process.argv[1]).lockProfile(process.argv[2]); process.exit(2); } catch(e) { console.log(e.message.split(':')[0]); }`, helper, f.profile], { encoding: "utf8" });
  assert.equal(result.status, 0);
  assert.equal(result.stdout.trim(), "REDNOTE_SESSION_BUSY");
  assert.equal(f.state.launches, 1);
});

test("authentication failure frees the real profile for manual login", async (t) => {
  const f = fixture(t);
  f.page.goto = async () => { throw new Error("REDNOTE_ACCESS_RESTRICTED: test challenge"); };
  const browser = await persistentBrowser(f.chromium, f.profile, {});
  const page = await browser.newPage();
  await assert.rejects(page.goto("https://www.xiaohongshu.com"), /REDNOTE_ACCESS_RESTRICTED/);
  await page.close(); await browser.close();
  assert.equal(f.state.closes, 1);
  const release = lockProfile(f.profile); release();
});

test("failed startup releases its lock, allowing a corrected launch", async (t) => {
  const f = fixture(t);
  await assert.rejects(persistentBrowser({ launchPersistentContext: async () => { throw new Error("launch failed"); } }, f.profile, {}), /launch failed/);
  await persistentBrowser(f.chromium, f.profile, {});
  assert.equal(f.state.launches, 1);
});

test("a lock from a finished process can be recovered without deleting the profile", async (t) => {
  const f = fixture(t);
  const child = spawnSync(process.execPath, ["-e", ""], { encoding: "utf8" });
  fs.writeFileSync(`${f.profile}.lock`, JSON.stringify({ pid: child.pid, id: "finished" }), "utf8");
  const release = lockProfile(f.profile);
  assert.equal(fs.existsSync(`${f.profile}.lock`), true);
  release();
  assert.equal(fs.existsSync(`${f.profile}.lock`), false);
});
