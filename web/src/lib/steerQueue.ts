import type { ReplyReference } from "../types";

export interface PendingSteerItem {
  query: string;
  rawText: string;
  replyTo: ReplyReference | null;
  userMessageId: string;
  ackId: string;
  directTool: boolean;
  structured: boolean;
  adoptKeys?: string[];
}

export interface CoalescedSteerBatch {
  query: string;
  rawText: string;
  replyTo: ReplyReference | null;
  items: PendingSteerItem[];
  directTool: boolean;
  structured: boolean;
  adoptKeys: string[];
}

interface PendingAdoptEntry {
  key: string;
  ref: ReplyReference;
  prompt: string;
}

export interface ScheduleAdoptInput {
  ref: ReplyReference;
  prompt: string;
  isFirstRunRunning: boolean;
  onFlush: (merged: { ref: ReplyReference; prompt: string; keys: string[] }) => void;
  onStateChange?: () => void;
}

export interface SteerCoordinatorOptions {
  sameAdoptCooldownMs?: number;
  firstRunAdoptDebounceMs?: number;
  rapidAdoptDebounceMs?: number;
  now?: () => number;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
}

const ORIGIN_PREFIX_RE = /^(?:出发地\s*[：:][^\r\n]+|当前默认出发地为[^。\r\n]*[。\r\n]+)\s*/;
const PLANNER_PREFIX_RE = /^@(?:本地模型|旅程助手|旅行助手)(?=$|[\s，,。；;！？!?\u4e00-\u9fffA-Za-z0-9])\s*/;

function stripSteerPrefixes(text: string): string {
  return text
    .replace(ORIGIN_PREFIX_RE, "")
    .replace(PLANNER_PREFIX_RE, "")
    .trim();
}

function mergeReplyReferences(items: Array<ReplyReference | null>): ReplyReference | null {
  const present = items.filter((item): item is ReplyReference => Boolean(item));
  if (present.length === 0) return null;
  if (present.length === 1) return present[0];

  const latest = present[present.length - 1];
  const labels: string[] = [];
  const summaries: string[] = [];
  for (const ref of present) {
    const label = (ref.itemLabel ?? "").trim();
    if (label && !labels.includes(label)) labels.push(label);
    const summary = (ref.summary ?? "").trim();
    if (summary && !summaries.includes(summary)) summaries.push(summary);
  }
  const combinedLabel = labels.join("、").slice(0, 160);
  const combinedSummary = summaries.join("；").slice(0, 300);

  return {
    ...(latest.callId ? { callId: latest.callId } : {}),
    ...(latest.tool ? { tool: latest.tool } : {}),
    persona: latest.persona,
    ...(latest.cardType ? { cardType: latest.cardType } : {}),
    ...(combinedLabel ? { itemLabel: combinedLabel } : {}),
    summary: combinedSummary || latest.summary,
  };
}

/** Build a normalized deduplication key for an "adopt / 改用此项" action. */
export function buildAdoptKey(
  ref: ReplyReference | null | undefined,
  prompt: string,
): string {
  const normalizedPrompt = prompt.trim().replace(/\s+/g, " ");
  const callId = (ref?.callId ?? "").trim();
  const cardType = (ref?.cardType ?? "").trim().toLowerCase();
  const itemLabel = (ref?.itemLabel ?? "").trim();
  return `${callId}|${cardType}|${itemLabel}|${normalizedPrompt}`;
}

/** Pop the next dispatchable contiguous batch from a pending steer queue. */
export function takeNextSteerBatch(queue: PendingSteerItem[]): {
  batch: PendingSteerItem[];
  rest: PendingSteerItem[];
} {
  if (queue.length === 0) return { batch: [], rest: [] };
  const first = queue[0];
  if (first.directTool || first.structured) {
    return { batch: [first], rest: queue.slice(1) };
  }
  let splitIndex = 1;
  while (
    splitIndex < queue.length &&
    !queue[splitIndex].directTool &&
    !queue[splitIndex].structured
  ) {
    splitIndex += 1;
  }
  return {
    batch: queue.slice(0, splitIndex),
    rest: queue.slice(splitIndex),
  };
}

/** Merge contiguous normal steer items into one instruction without losing clauses or reply metadata. */
export function coalesceSteerBatch(items: PendingSteerItem[]): CoalescedSteerBatch {
  if (items.length === 0) {
    throw new Error("coalesceSteerBatch requires at least one item");
  }
  if (items.length === 1) {
    const only = items[0];
    return {
      query: only.query,
      rawText: only.rawText,
      replyTo: only.replyTo,
      items: [only],
      directTool: only.directTool,
      structured: only.structured,
      adoptKeys: [...(only.adoptKeys ?? [])],
    };
  }

  const first = items[0];
  const leadingOriginMatch = first.query.match(ORIGIN_PREFIX_RE);
  const leadingOrigin = leadingOriginMatch ? leadingOriginMatch[0] : "";
  const bodyAfterOrigin = first.query.slice(leadingOrigin.length);
  const leadingPlannerMatch = bodyAfterOrigin.match(PLANNER_PREFIX_RE);
  const leadingPlanner = leadingPlannerMatch ? leadingPlannerMatch[0] : "";

  const firstClause = stripSteerPrefixes(first.query);
  const clauses: string[] = [];
  const seenClauses = new Set<string>();
  const addClause = (clause: string) => {
    const trimmed = clause.trim();
    if (!trimmed || seenClauses.has(trimmed)) return;
    seenClauses.add(trimmed);
    clauses.push(trimmed);
  };
  addClause(firstClause || first.query.trim());

  const rawClauses: string[] = [];
  const seenRaw = new Set<string>();
  const addRaw = (raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed || seenRaw.has(trimmed)) return;
    seenRaw.add(trimmed);
    rawClauses.push(trimmed);
  };
  addRaw(stripSteerPrefixes(first.rawText) || first.rawText.trim());

  const adoptKeySet = new Set<string>(first.adoptKeys ?? []);
  for (let i = 1; i < items.length; i += 1) {
    const item = items[i];
    addClause(stripSteerPrefixes(item.query) || item.query.trim());
    addRaw(stripSteerPrefixes(item.rawText) || item.rawText.trim());
    for (const key of item.adoptKeys ?? []) {
      adoptKeySet.add(key);
    }
  }

  const prefix = `${leadingOrigin}${leadingPlanner}`;
  return {
    query: `${prefix}${clauses.join("；")}`.trim(),
    rawText: `${leadingPlanner}${rawClauses.join("；")}`.trim(),
    replyTo: mergeReplyReferences(items.map((item) => item.replyTo)),
    items: [...items],
    directTool: Boolean(first.directTool),
    structured: Boolean(first.structured),
    adoptKeys: Array.from(adoptKeySet),
  };
}

/** Coordinate mid-run /steer queuing, coalescing, and first-run/rapid-click adopt debounce. */
export class SteerDispatchCoordinator {
  private readonly sameAdoptCooldownMs: number;
  private readonly firstRunAdoptDebounceMs: number;
  private readonly rapidAdoptDebounceMs: number;
  private readonly now: () => number;
  private readonly setTimer: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  private readonly clearTimer: (id: ReturnType<typeof setTimeout>) => void;

  private _currentRunId: string | null = null;
  private _dispatchInFlight = false;
  private _dispatchSeq = 0;
  private _activeDispatchToken = 0;
  private _queue: PendingSteerItem[] = [];
  private _recentAdoptAt = new Map<string, number>();
  private _lastAdoptDispatchAt = -Infinity;
  private _pendingAdoptBuffer: PendingAdoptEntry[] = [];
  private _adoptTimer: ReturnType<typeof setTimeout> | null = null;
  private _inFlightAdoptKeys = new Set<string>();

  constructor(options: SteerCoordinatorOptions = {}) {
    this.sameAdoptCooldownMs = options.sameAdoptCooldownMs ?? 1500;
    this.firstRunAdoptDebounceMs = options.firstRunAdoptDebounceMs ?? 500;
    this.rapidAdoptDebounceMs = options.rapidAdoptDebounceMs ?? 400;
    this.now = options.now ?? (() => Date.now());
    this.setTimer = options.setTimer ?? ((fn, ms) => globalThis.setTimeout(fn, ms));
    this.clearTimer = options.clearTimer ?? ((id) => globalThis.clearTimeout(id));
  }

  get currentRunId(): string | null {
    return this._currentRunId;
  }

  setCurrentRunId(runId: string | null): void {
    this._currentRunId = runId;
  }

  isDispatching(): boolean {
    return this._dispatchInFlight;
  }

  beginDispatch(): number {
    this._dispatchInFlight = true;
    this._dispatchSeq += 1;
    this._activeDispatchToken = this._dispatchSeq;
    return this._activeDispatchToken;
  }

  endDispatch(token?: number): void {
    if (token !== undefined && token !== this._activeDispatchToken) {
      return;
    }
    this._dispatchInFlight = false;
  }

  queuedCount(): number {
    return this._queue.length;
  }

  pendingAdoptKeys(): Set<string> {
    const keys = new Set<string>(this._inFlightAdoptKeys);
    for (const entry of this._pendingAdoptBuffer) {
      keys.add(entry.key);
    }
    for (const item of this._queue) {
      for (const key of item.adoptKeys ?? []) {
        keys.add(key);
      }
    }
    return keys;
  }

  enqueue(item: PendingSteerItem): number {
    this._queue.push(item);
    return this._queue.length;
  }

  drainNextBatch(): CoalescedSteerBatch | null {
    if (this._queue.length === 0) return null;
    const { batch, rest } = takeNextSteerBatch(this._queue);
    this._queue = rest;
    if (batch.length === 0) return null;
    return coalesceSteerBatch(batch);
  }

  scheduleAdopt(input: ScheduleAdoptInput): "immediate" | "debounced" | "duplicate" {
    const { ref, prompt, isFirstRunRunning, onFlush, onStateChange } = input;
    const key = buildAdoptKey(ref, prompt);
    const ts = this.now();

    for (const [k, prevTs] of this._recentAdoptAt.entries()) {
      if (ts - prevTs > Math.max(10_000, this.sameAdoptCooldownMs * 4)) {
        this._recentAdoptAt.delete(k);
      }
    }

    const activeQueued = this._queue.some((item) => item.adoptKeys?.includes(key));
    const alreadyPending =
      this._pendingAdoptBuffer.some((entry) => entry.key === key) ||
      this._inFlightAdoptKeys.has(key) ||
      activeQueued;
    const prevAdoptTs = this._recentAdoptAt.get(key);
    if (
      alreadyPending ||
      (prevAdoptTs !== undefined && ts - prevAdoptTs < this.sameAdoptCooldownMs)
    ) {
      return "duplicate";
    }
    this._recentAdoptAt.set(key, ts);

    const rapidFollowup =
      this._pendingAdoptBuffer.length > 0 ||
      this._dispatchInFlight ||
      ts - this._lastAdoptDispatchAt < this.rapidAdoptDebounceMs;

    const delay = isFirstRunRunning
      ? this.firstRunAdoptDebounceMs
      : rapidFollowup
        ? this.rapidAdoptDebounceMs
        : 0;

    if (delay === 0) {
      this._lastAdoptDispatchAt = ts;
      this._inFlightAdoptKeys.add(key);
      onStateChange?.();
      onFlush({ ref, prompt, keys: [key] });
      return "immediate";
    }

    this._pendingAdoptBuffer.push({ key, ref, prompt });
    if (this._adoptTimer !== null) {
      this.clearTimer(this._adoptTimer);
    }
    this._adoptTimer = this.setTimer(() => {
      this._adoptTimer = null;
      const buffered = this._pendingAdoptBuffer.splice(0, this._pendingAdoptBuffer.length);
      if (buffered.length === 0) {
        onStateChange?.();
        return;
      }
      const coalesced = coalesceSteerBatch(
        buffered.map((entry, idx) => ({
          query: entry.prompt,
          rawText: entry.prompt,
          replyTo: entry.ref,
          userMessageId: `adopt-msg-${idx}`,
          ackId: `adopt-ack-${idx}`,
          directTool: false,
          structured: false,
          adoptKeys: [entry.key],
        })),
      );
      const keys = buffered.map((entry) => entry.key);
      for (const k of keys) {
        this._inFlightAdoptKeys.add(k);
      }
      this._lastAdoptDispatchAt = this.now();
      onStateChange?.();
      onFlush({
        ref: coalesced.replyTo ?? buffered[buffered.length - 1].ref,
        prompt: coalesced.query,
        keys,
      });
    }, delay);
    onStateChange?.();
    return "debounced";
  }

  clearInFlightAdoptKeys(keys?: string[]): void {
    if (!keys) {
      this._inFlightAdoptKeys.clear();
      return;
    }
    for (const key of keys) {
      this._inFlightAdoptKeys.delete(key);
    }
  }

  clearQueueAndTimers(): void {
    this._queue = [];
    if (this._adoptTimer !== null) {
      this.clearTimer(this._adoptTimer);
      this._adoptTimer = null;
    }
    this._pendingAdoptBuffer = [];
    this._inFlightAdoptKeys.clear();
  }

  reset(): void {
    this._currentRunId = null;
    this._dispatchInFlight = false;
    this._dispatchSeq += 1;
    this._activeDispatchToken = this._dispatchSeq;
    this._recentAdoptAt.clear();
    this._lastAdoptDispatchAt = -Infinity;
    this.clearQueueAndTimers();
  }
}
