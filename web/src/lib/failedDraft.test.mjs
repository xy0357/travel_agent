import assert from "node:assert/strict";
import test from "node:test";
import { isFailedRunStatus, sanitizeFailedAssistantAnswer } from "./failedDraft.ts";

test("isFailedRunStatus matches failed, timeout, and cancelled only", () => {
  assert.equal(isFailedRunStatus("failed"), true);
  assert.equal(isFailedRunStatus("timeout"), true);
  assert.equal(isFailedRunStatus("cancelled"), true);
  assert.equal(isFailedRunStatus("submitted"), false);
  assert.equal(isFailedRunStatus("stopped"), false);
  assert.equal(isFailedRunStatus(null), false);
});

test("sanitizeFailedAssistantAnswer strips appended generated summary from failed messages", () => {
  const mixed =
    "行程尚未通过校验，已停止重复生成。需要调整的内容：duplicate_activity。\n\n" +
    "行程已生成：拉萨 · 4天 · 2人 · 参考预算 ¥9017.0。";
  const cleaned = sanitizeFailedAssistantAnswer(mixed, true);
  assert.equal(
    cleaned,
    "行程尚未通过校验，已停止重复生成。需要调整的内容：duplicate_activity。",
  );
  // Even without explicit failed status flag, failure-prefixed text drops appended summary.
  assert.equal(sanitizeFailedAssistantAnswer(mixed, false), cleaned);
});

test("sanitizeFailedAssistantAnswer leaves normal submitted answer untouched", () => {
  const normal = "行程已生成：成都 · 3天 · 1人 · 参考预算 ¥2453.0。";
  assert.equal(sanitizeFailedAssistantAnswer(normal, false), normal);
  assert.match(sanitizeFailedAssistantAnswer(normal, true), /未生成可交付方案/);
});
