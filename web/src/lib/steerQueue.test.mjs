import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  buildAdoptKey,
  coalesceSteerBatch,
  SteerDispatchCoordinator,
  takeNextSteerBatch,
} from "./steerQueue.ts";

function makeTimerHarness(startMs = 1_000) {
  let currentMs = startMs;
  let nextTimerId = 1;
  const timers = new Map();

  return {
    now: () => currentMs,
    setTimer: (fn, delay) => {
      const id = nextTimerId++;
      timers.set(id, { fireAt: currentMs + delay, fn });
      return id;
    },
    clearTimer: (id) => {
      timers.delete(id);
    },
    advanceBy: (ms) => {
      currentMs += ms;
      while (true) {
        const due = Array.from(timers.entries())
          .filter(([, entry]) => entry.fireAt <= currentMs)
          .sort((a, b) => a[1].fireAt - b[1].fireAt);
        if (due.length === 0) break;
        const [id, entry] = due[0];
        timers.delete(id);
        entry.fn();
      }
    },
    pendingTimerCount: () => timers.size,
  };
}

describe("steerQueue", () => {
  it("coalesces normal steer items, preserves leading prefix once, merges replyTo, and isolates @tool/structured items", () => {
    const q = [
      {
        query: "出发地：上海\n@本地模型 改住西湖附近",
        rawText: "@本地模型 改住西湖附近",
        replyTo: {
          callId: "h1",
          tool: "data__flyai_hotels",
          persona: "点点",
          cardType: "hotel",
          itemLabel: "西湖国宾馆",
          summary: "点点 · 西湖国宾馆 ¥680/晚",
        },
        userMessageId: "m1",
        ackId: "a1",
        directTool: false,
        structured: false,
        adoptKeys: ["k1"],
      },
      {
        query: "出发地：上海\n@本地模型 预算改成1500",
        rawText: "@本地模型 预算改成1500",
        replyTo: null,
        userMessageId: "m2",
        ackId: "a2",
        directTool: false,
        structured: false,
      },
      {
        query: "出发地：上海\n@本地模型 改住西湖附近",
        rawText: "@本地模型 改住西湖附近",
        replyTo: {
          callId: "h2",
          tool: "data__flyai_hotels",
          persona: "点点",
          cardType: "hotel",
          itemLabel: "君悦酒店",
          summary: "点点 · 君悦酒店 ¥720/晚",
        },
        userMessageId: "m3",
        ackId: "a3",
        directTool: false,
        structured: false,
        adoptKeys: ["k2"],
      },
      {
        query: "@12306 查明晚杭州到上海车次",
        rawText: "@12306 查明晚杭州到上海车次",
        replyTo: null,
        userMessageId: "m4",
        ackId: "a4",
        directTool: true,
        structured: false,
      },
    ];

    const firstPop = takeNextSteerBatch(q);
    assert.equal(firstPop.batch.length, 3);
    assert.equal(firstPop.rest.length, 1);

    const merged = coalesceSteerBatch(firstPop.batch);
    assert.equal(
      merged.query,
      "出发地：上海\n@本地模型 改住西湖附近；预算改成1500",
    );
    assert.equal(merged.rawText, "@本地模型 改住西湖附近；预算改成1500");
    assert.deepEqual(merged.adoptKeys, ["k1", "k2"]);
    assert.equal(merged.replyTo?.callId, "h2");
    assert.equal(merged.replyTo?.itemLabel, "西湖国宾馆、君悦酒店");
    assert.ok(merged.replyTo?.summary.includes("西湖国宾馆"));
    assert.ok(merged.replyTo?.summary.includes("君悦酒店"));
    assert.ok((merged.replyTo?.itemLabel?.length ?? 0) <= 160);
    assert.ok((merged.replyTo?.summary.length ?? 0) <= 300);

    const secondPop = takeNextSteerBatch(firstPop.rest);
    assert.equal(secondPop.batch.length, 1);
    assert.equal(secondPop.batch[0].directTool, true);
    assert.equal(secondPop.rest.length, 0);
  });

  it("queues rapid mid-run steers B and C while A is in flight and coalesces them against run2", () => {
    const coord = new SteerDispatchCoordinator();
    coord.setCurrentRunId("run1");

    const tokenA = coord.beginDispatch();
    assert.equal(coord.isDispatching(), true);

    coord.enqueue({
      query: "@本地模型 预算1500",
      rawText: "@本地模型 预算1500",
      replyTo: null,
      userMessageId: "mB",
      ackId: "aB",
      directTool: false,
      structured: false,
    });
    coord.enqueue({
      query: "@本地模型 带婴儿车",
      rawText: "@本地模型 带婴儿车",
      replyTo: null,
      userMessageId: "mC",
      ackId: "aC",
      directTool: false,
      structured: false,
    });
    assert.equal(coord.queuedCount(), 2);

    // Simulate A's /steer returning run2
    coord.setCurrentRunId("run2");
    const drained = coord.drainNextBatch();
    assert.ok(drained);
    assert.equal(coord.currentRunId, "run2");
    assert.equal(drained.query, "@本地模型 预算1500；带婴儿车");
    assert.equal(coord.queuedCount(), 0);

    coord.endDispatch(tokenA);
    assert.equal(coord.isDispatching(), false);
  });

  it("handles initial in-flight createRun queuing, stale dispatch token isolation, and reset cancellation", () => {
    const timerHarness = makeTimerHarness();
    const coord = new SteerDispatchCoordinator({
      now: timerHarness.now,
      setTimer: timerHarness.setTimer,
      clearTimer: timerHarness.clearTimer,
    });

    const staleToken = coord.beginDispatch();
    coord.enqueue({
      query: "@本地模型 早点出发",
      rawText: "@本地模型 早点出发",
      replyTo: null,
      userMessageId: "m1",
      ackId: "a1",
      directTool: false,
      structured: false,
    });

    // Simulate createRun resolving run1 then resetting on session switch
    coord.setCurrentRunId("run1");
    const batch = coord.drainNextBatch();
    assert.equal(batch?.query, "@本地模型 早点出发");

    coord.reset();
    const newSessionToken = coord.beginDispatch();
    // Old dispatch finishing late must not clear newSessionToken's in-flight state.
    coord.endDispatch(staleToken);
    assert.equal(coord.isDispatching(), true);
    coord.endDispatch(newSessionToken);
    assert.equal(coord.isDispatching(), false);

    // Scheduled debounce timer is cleared by reset() and never fires.
    let fired = 0;
    const outcome = coord.scheduleAdopt({
      ref: { callId: "c1", persona: "12306", cardType: "rail", itemLabel: "G101", summary: "G101" },
      prompt: "@本地模型 改用这班车次（G101）更新行程",
      isFirstRunRunning: true,
      onFlush: () => {
        fired += 1;
      },
    });
    assert.equal(outcome, "debounced");
    assert.equal(timerHarness.pendingTimerCount(), 1);
    coord.reset();
    timerHarness.advanceBy(2_000);
    assert.equal(fired, 0);
  });

  it("debounces and coalesces first-run and rapid multi-item adopts while suppressing same-item duplicates", () => {
    const timerHarness = makeTimerHarness();
    const coord = new SteerDispatchCoordinator({
      now: timerHarness.now,
      setTimer: timerHarness.setTimer,
      clearTimer: timerHarness.clearTimer,
      sameAdoptCooldownMs: 1500,
      firstRunAdoptDebounceMs: 500,
      rapidAdoptDebounceMs: 400,
    });

    const ref1 = {
      callId: "c1",
      tool: "rail__get-tickets",
      persona: "12306",
      cardType: "rail",
      itemLabel: "G101",
      summary: "12306 · G101 08:00-09:00",
    };
    const prompt1 = "@本地模型 改用这班车次（G101）更新行程";
    const key1 = buildAdoptKey(ref1, prompt1);

    const ref2 = {
      callId: "c2",
      tool: "data__flyai_hotels",
      persona: "点点",
      cardType: "hotel",
      itemLabel: "西湖国宾馆",
      summary: "点点 · 西湖国宾馆",
    };
    const prompt2 = "@本地模型 住宿选用「西湖国宾馆」并重算预算与路线";
    const key2 = buildAdoptKey(ref2, prompt2);

    const flushes = [];
    // 1) First-run running: clicks 1 and 2 coalesce within 500ms
    assert.equal(
      coord.scheduleAdopt({
        ref: ref1,
        prompt: prompt1,
        isFirstRunRunning: true,
        onFlush: (m) => flushes.push(m),
      }),
      "debounced",
    );
    // Immediate duplicate click suppressed
    assert.equal(
      coord.scheduleAdopt({
        ref: ref1,
        prompt: prompt1,
        isFirstRunRunning: true,
        onFlush: (m) => flushes.push(m),
      }),
      "duplicate",
    );
    assert.equal(coord.pendingAdoptKeys().has(key1), true);

    timerHarness.advanceBy(250);
    assert.equal(flushes.length, 0);
    assert.equal(
      coord.scheduleAdopt({
        ref: ref2,
        prompt: prompt2,
        isFirstRunRunning: true,
        onFlush: (m) => flushes.push(m),
      }),
      "debounced",
    );
    assert.equal(coord.pendingAdoptKeys().has(key2), true);

    // 250ms is not enough since timer reset to +500ms
    timerHarness.advanceBy(300);
    assert.equal(flushes.length, 0);

    timerHarness.advanceBy(200);
    assert.equal(flushes.length, 1);
    assert.ok(flushes[0].prompt.includes("G101"));
    assert.ok(flushes[0].prompt.includes("西湖国宾馆"));
    assert.deepEqual(flushes[0].keys, [key1, key2]);
    // Both keys remain locked while in flight until explicitly cleared
    assert.equal(coord.pendingAdoptKeys().has(key1), true);
    assert.equal(coord.pendingAdoptKeys().has(key2), true);

    coord.clearInFlightAdoptKeys(flushes[0].keys);
    assert.equal(coord.pendingAdoptKeys().size, 0);

    // 2) After cooldown, idle single click fires immediately (0ms), rapid follow-up coalesces at 400ms
    timerHarness.advanceBy(2_000);
    assert.equal(
      coord.scheduleAdopt({
        ref: ref1,
        prompt: prompt1,
        isFirstRunRunning: false,
        onFlush: (m) => flushes.push(m),
      }),
      "immediate",
    );
    assert.equal(flushes.length, 2);
    assert.equal(
      coord.scheduleAdopt({
        ref: ref2,
        prompt: prompt2,
        isFirstRunRunning: false,
        onFlush: (m) => flushes.push(m),
      }),
      "debounced",
    );
    timerHarness.advanceBy(399);
    assert.equal(flushes.length, 2);
    timerHarness.advanceBy(1);
    assert.equal(flushes.length, 3);
    assert.equal(flushes[2].prompt, prompt2);
  });
});
