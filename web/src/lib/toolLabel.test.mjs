import assert from "node:assert/strict";
import { test } from "node:test";
import { toolDisplayLabel, toolResultLabels } from "./toolLabel.ts";

test("tool labels distinguish user-visible operations without internal identifiers", () => {
  assert.equal(toolDisplayLabel("rednote__search_notes"), "搜索攻略");
  assert.equal(toolDisplayLabel("rednote__get_note_content"), "读取笔记正文");
  assert.equal(toolDisplayLabel("data__diandian_ask"), "向点点了解攻略");
  assert.equal(toolDisplayLabel("open_meteo__geocoding"), "查询天气地点");
  assert.equal(toolDisplayLabel("open_meteo__weather_forecast"), "查询天气预报");
  assert.equal(toolDisplayLabel("local__submit_answer"), "提交行程");
  assert.equal(toolDisplayLabel("future__operation"), "资料服务");
  assert.equal(toolDisplayLabel(undefined), undefined);
});

test("partial success and failure within one service remain individually actionable", () => {
  const events = [
    { kind: "tool_result", status: "success", tool: "rednote__search_notes" },
    { kind: "tool_result", status: "error", tool: "rednote__get_note_content" },
    { kind: "tool_result", status: "success", tool: "data__diandian_ask" },
  ];

  assert.deepEqual(toolResultLabels(events, "success"), ["搜索攻略", "向点点了解攻略"]);
  assert.deepEqual(toolResultLabels(events, "error"), ["读取笔记正文"]);
});
