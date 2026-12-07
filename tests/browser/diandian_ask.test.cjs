"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const { ask } = require("../../scripts/rednote/diandian_ask.cjs");

test("CDP ask waits for the editor, sends once, and closes only its owned page", async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "diandian-adapter-"));
  assert.equal(path.dirname(path.resolve(dir)), path.resolve(os.tmpdir()));
  const adapterPath = path.join(dir, "adapter.mjs");
  await fs.writeFile(adapterPath, "export const buildAskEvaluateJs = q => q; export const buildAskResult = r => [r];", "utf8");
  const steps = [];
  let raw = { ok: true, answer: "建议", sources: [] };
  const page = {
    goto: async url => steps.push(url),
    waitForFunction: async () => steps.push("ready"),
    waitForTimeout: async ms => { assert.equal(ms, 1500); steps.push("scene mounted"); },
    evaluate: async query => { steps.push(query); return raw; },
    close: async () => steps.push("page closed"),
  };
  const browserType = { connectOverCDP: async () => ({
    contexts: () => [{ newPage: async () => page }],
    close: async () => assert.fail("must not close the shared browser"),
  }) };
  const args = { adapterPath, endpoint: "http://127.0.0.1:9223", question: "杭州风景", timeout: 45, sourceLimit: 8 };
  try {
    assert.equal((await ask(args, browserType))[0].answer, "建议");
    assert.deepEqual(steps, ["https://www.xiaohongshu.com/ai_chat", "ready", "scene mounted", "杭州风景", "page closed"]);
    steps.length = 0;
    raw = { ok: false, error: "answer_timeout" };
    await assert.rejects(ask(args, browserType), /DIANDIAN_TIMEOUT/);
    assert.equal(steps.filter(x => x === "杭州风景").length, 1);
    assert.equal(steps.at(-1), "page closed");
  } finally { await fs.rm(dir, { recursive: true, force: true }); }
});

test("CDP ask rejects remote and credential-bearing endpoints before connecting", async () => {
  const browserType = { connectOverCDP: async () => assert.fail("untrusted endpoint") };
  for (const endpoint of ["https://127.0.0.1:9223", "http://example.com:9223", "http://user:pass@localhost:9223"]) {
    await assert.rejects(ask({ endpoint }, browserType), /REDNOTE_CDP_INVALID/);
  }
});
