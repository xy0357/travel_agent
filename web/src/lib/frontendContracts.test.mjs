import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  api,
  canonicalWorkspaceKey,
  computeItineraryReadOnly,
  enrichmentDedupKey,
  shouldAutoSaveOfflineTrip,
} from "./api.ts";
import { safeMarkdownHref, safeMarkdownImageSrc } from "./safeHref.ts";

describe("frontendContracts", () => {
  it("safeMarkdownImageSrc enforces same-origin media allowlist and blocks external/LAN URLs", () => {
    assert.equal(
      safeMarkdownImageSrc("/api/runs/run_123/rednote-images/0"),
      "/api/runs/run_123/rednote-images/0",
    );
    assert.equal(
      safeMarkdownImageSrc("/api/destination-image?destination=%E6%9D%AD%E5%B7%9E"),
      "/api/destination-image?destination=%E6%9D%AD%E5%B7%9E",
    );
    assert.equal(
      safeMarkdownImageSrc("/images/destinations/hangzhou.webp"),
      "/images/destinations/hangzhou.webp",
    );

    assert.equal(safeMarkdownImageSrc(""), undefined);
    assert.equal(safeMarkdownImageSrc("https://attacker.example/pixel.png"), undefined);
    assert.equal(safeMarkdownImageSrc("http://127.0.0.1:8080/internal.png"), undefined);
    assert.equal(safeMarkdownImageSrc("http://192.168.1.1/admin.png"), undefined);
    assert.equal(safeMarkdownImageSrc("//evil.example/track.png"), undefined);
    assert.equal(safeMarkdownImageSrc("javascript:alert(1)"), undefined);
    assert.equal(safeMarkdownImageSrc("data:image/png;base64,iVBOR"), undefined);
    assert.equal(safeMarkdownImageSrc("/api/settings"), undefined);
    assert.equal(safeMarkdownImageSrc("/api/runs/run_123/itinerary"), undefined);
    assert.equal(safeMarkdownImageSrc("/images/../../api/settings"), undefined);
    assert.equal(safeMarkdownImageSrc("/images\\foo.png"), undefined);

    assert.equal(safeMarkdownHref("https://example.com"), "https://example.com");
  });

  it("enrichmentDedupKey ignores transport sseId across SSE and getRun snapshot polling", () => {
    const fromSse = {
      id: "ev-1",
      sseId: "12",
      kind: "agent_progress",
      label: "点点正在后台整理攻略",
      detail: "已检索西湖周边玩法",
      status: "running",
      timestamp: "刚刚",
      mode: "background_enrichment",
    };
    const fromSnapshot = {
      id: "ev-snapshot-9",
      kind: "agent_progress",
      label: "点点正在后台整理攻略",
      detail: "已检索西湖周边玩法",
      status: "running",
      timestamp: "10:00",
      mode: "background_enrichment",
    };
    assert.equal(enrichmentDedupKey(fromSse), enrichmentDedupKey(fromSnapshot));

    const distinctEvent = {
      ...fromSnapshot,
      callId: "call_abc",
      tool: "data__diandian_ask",
    };
    assert.notEqual(enrichmentDedupKey(fromSse), enrichmentDedupKey(distinctEvent));
  });

  it("canonicalWorkspaceKey scopes workspace state by session before runId", () => {
    assert.equal(canonicalWorkspaceKey("sess-1", "run-a"), "session:sess-1");
    assert.equal(canonicalWorkspaceKey("sess-1", "run-b"), "session:sess-1");
    assert.equal(canonicalWorkspaceKey("", "run-a"), "run-a");
    assert.equal(canonicalWorkspaceKey("   ", "run-b"), "run-b");
    assert.equal(canonicalWorkspaceKey("", ""), null);
  });

  it("isReplayItinerary enforces read-only mode and skips offline cache auto-save", () => {
    assert.equal(computeItineraryReadOnly({ isOffline: false, isCachedItinerary: false, isReplayItinerary: false }), false);
    assert.equal(computeItineraryReadOnly({ isOffline: false, isCachedItinerary: false, isReplayItinerary: true }), true);
    assert.equal(computeItineraryReadOnly({ isOffline: false, isCachedItinerary: true, isReplayItinerary: false }), true);
    assert.equal(computeItineraryReadOnly({ isOffline: true, isCachedItinerary: false, isReplayItinerary: false }), true);

    const sampleItinerary = { days: [{ date: "2026-10-01", items: [] }] };
    assert.equal(
      shouldAutoSaveOfflineTrip({
        publicMode: false,
        itineraryReadOnly: false,
        isReplayItinerary: false,
        targetRunId: "run-1",
        itineraryStatus: "submitted",
        itinerary: sampleItinerary,
      }),
      true,
    );
    assert.equal(
      shouldAutoSaveOfflineTrip({
        publicMode: false,
        itineraryReadOnly: true,
        isReplayItinerary: true,
        targetRunId: "replay-1",
        itineraryStatus: "replayed",
        itinerary: sampleItinerary,
      }),
      false,
    );
    assert.equal(
      shouldAutoSaveOfflineTrip({
        publicMode: false,
        itineraryReadOnly: false,
        isReplayItinerary: true,
        targetRunId: "replay-1",
        itineraryStatus: "submitted",
        itinerary: sampleItinerary,
      }),
      false,
    );
  });

  it("api.listSessions omits redundant user_id query parameter", async () => {
    const requestedUrls = [];
    const originalFetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
      requestedUrls.push(String(url));
      return new Response(JSON.stringify({ sessions: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    };
    try {
      await api.listSessions({ userId: "should-not-appear", limit: 20 });
      assert.equal(requestedUrls.length, 1);
      assert.equal(requestedUrls[0], "/api/sessions?limit=20");
      assert.equal(requestedUrls[0].includes("user_id"), false);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
});
