const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { runLogin, xiaohongshuCookies } = require("../../scripts/rednote/rednote_login.cjs");

function fixture(t, cookies) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "rednote-login-test-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const state = { closed: false, saved: null, options: null, profile: null };
  const page = { goto: async () => {} };
  const context = { pages: () => [page], cookies: async () => cookies,
    close: async () => { state.closed = true; } };
  return { state, args: {
    profileDir: path.join(dir, "edge"),
    chromium: { launchPersistentContext: async (profile, options) => {
      state.profile = profile; state.options = options; return context;
    } },
    cookieManager: { saveCookies: async (value) => { state.saved = value; } },
    timeoutSeconds: 30,
  } };
}

test("only cookies for xiaohongshu.com are retained", () => {
  const result = xiaohongshuCookies([
    { name: "a", domain: ".xiaohongshu.com" },
    { name: "b", domain: "www.xiaohongshu.com" },
    { name: "c", domain: ".example.com" },
  ]);
  assert.deepEqual(result.map((cookie) => cookie.name), ["a", "b"]);
});

test("cancelled confirmation closes the profile without replacing the compatibility cookie file", async (t) => {
  const { state, args } = fixture(t, [{ name: "session", domain: ".xiaohongshu.com" }]);
  await assert.rejects(runLogin({ ...args, confirmLogin: async () => false }), /LOGIN_NOT_CONFIRMED/);
  assert.equal(state.saved, null);
  assert.equal(state.closed, true);
  assert.equal(fs.existsSync(`${args.profileDir}.lock`), false);
});

test("confirmed login uses a persistent Edge profile and saves only Xiaohongshu cookies", async (t) => {
  const { state, args } = fixture(t, [
    { name: "session", domain: ".xiaohongshu.com" },
    { name: "unrelated", domain: ".example.com" },
  ]);
  await runLogin({ ...args, confirmLogin: async () => true });
  assert.equal(state.profile, args.profileDir);
  assert.equal(state.options.headless, false);
  assert.equal(state.options.proxy, undefined);
  assert.deepEqual(state.options.args, ["--no-proxy-server"]);
  assert.deepEqual(state.saved.map((cookie) => cookie.name), ["session"]);
  assert.equal(state.closed, true);
});

test("empty login state is rejected without replacing the cookie file", async (t) => {
  const { state, args } = fixture(t, []);
  await assert.rejects(runLogin({ ...args, confirmLogin: async () => true }), /NO_XIAOHONGSHU_COOKIES/);
  assert.equal(state.saved, null);
  assert.equal(state.closed, true);
});

test("a closed confirmation channel is rejected before loading browser modules", () => {
  const result = spawnSync(process.execPath, [path.resolve(__dirname, "../../scripts/rednote/rednote_login.cjs")], {
    encoding: "utf8", input: "", env: { ...process.env,
      REDNOTE_PLAYWRIGHT_MODULE: "must-not-be-loaded",
      REDNOTE_COOKIE_MANAGER_MODULE: "must-not-be-loaded",
      REDNOTE_COOKIE_PATH: "unused-cookies.json", REDNOTE_PROFILE_DIR: "unused-profile",
    },
  });
  assert.equal(result.status, 1);
  assert.match(result.stderr, /LOGIN_TERMINAL_REQUIRED/);
  assert.equal(result.stderr.includes("Cannot find module"), false);
});
