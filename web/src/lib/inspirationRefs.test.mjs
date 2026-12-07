import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { normalizeAgentItinerary } from "./normalize.ts";
import { openItineraryPrintView } from "./printItinerary.ts";

const canonicalUrl = "https://www.xiaohongshu.com/explore/offline-note";
const canonicalIdentity = `url-sha256:${"a".repeat(64)}`;
const rawReference = {
  identity: canonicalIdentity,
  note_id: null,
  note_identity: canonicalIdentity,
  title: "离线攻略标题",
  url: canonicalUrl + "?token" + "=must-not-render#fragment",
  label: "模型提供的文字应被忽略",
  body: "正文不得进入视图或打印件。",
  item_id: "internal-item-id",
  tool_call_id: "internal-call-id",
};

test("normalization exposes only a clean, deduplicated inspiration link", () => {
  const itinerary = normalizeAgentItinerary({
    request_summary: { destination: "杭州" },
    inspiration_refs: [rawReference, rawReference],
  });

  assert.equal(itinerary.inspirationRefs.length, 1);
  assert.deepEqual(itinerary.inspirationRefs[0], {
    identity: canonicalIdentity,
    title: "离线攻略标题",
    url: canonicalUrl,
    label: "攻略灵感，仅供参考",
  });
  assert.doesNotMatch(JSON.stringify(itinerary.inspirationRefs), /正文不得|token[=]|item_id|tool_call_id/);
});

test("normalization rejects untrusted domains and inconsistent identities", () => {
  const itinerary = normalizeAgentItinerary({
    request_summary: { destination: "杭州" },
    inspiration_refs: [
      { ...rawReference, url: "https://attacker.example/note" },
      { ...rawReference, identity: "note:expected", note_id: "forged" },
      { ...rawReference, identity: "url-sha256:fake" },
    ],
  });

  assert.deepEqual(itinerary.inspirationRefs, []);
});

test("sources tab labels inspiration separately from factual sources", () => {
  const component = readFileSync(new URL("../components/TripDetails.tsx", import.meta.url), "utf8");

  assert.match(component, /攻略灵感，仅供参考/);
  assert.match(component, /itinerary\.inspirationRefs/);
  assert.match(component, /rel="noopener noreferrer"/);
  assert.doesNotMatch(component, /inspirationRef\.body|ref\.body|item_id|tool_call_id/);
});

test("print export includes clean inspiration references without article bodies", () => {
  const previousWindow = globalThis.window;
  let html = "";
  const popup = { opener: {}, document: { open() {}, write(value) { html = value; }, close() {} } };
  globalThis.window = { open: () => popup };
  try {
    assert.equal(openItineraryPrintView({
      destination: "杭州",
      title: "测试行程",
      dateRange: "日期待确认",
      travelers: null,
      summary: "离线样例",
      days: [],
      transport: [],
      budgetBreakdown: [],
      estimatedCost: null,
      sources: [],
      unconfirmed: [],
      inspirationRefs: [{
        identity: canonicalIdentity,
        title: "离线攻略标题",
        url: canonicalUrl,
        label: "攻略灵感，仅供参考",
        body: "正文不得进入打印件。",
        item_id: "internal-item-id",
        tool_call_id: "internal-call-id",
      }],
    }), true);
    assert.equal(popup.opener, null);
    assert.match(html, /攻略灵感，仅供参考/);
    assert.match(html, /https:\/\/www\.xiaohongshu\.com\/explore\/offline-note/);
    assert.doesNotMatch(html, /正文不得进入|token[=]|internal-item-id|internal-call-id/);
  } finally {
    globalThis.window = previousWindow;
  }
});
