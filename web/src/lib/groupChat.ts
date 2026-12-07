import { humanizeProgressLabel, toolDisplayLabel, toolSpeakerPersona } from "./toolLabel.ts";
import type { ToolSpeakerPersona } from "./toolLabel.ts";
import type {
  BackgroundEnrichmentState,
  ChatMessage,
  GuideHighlight,
  Itinerary,
  ItineraryDiff,
  ReplyReference,
  RouteProximityBadge,
  ToolCard,
  ToolCardItem,
  TraceEvent,
} from "../types";

type MentionSegment = { text: string; mention: boolean };

/** Split text into plain and @mention segments for display. */
export function parseMentionTokens(text: string): MentionSegment[] {
  const pattern = /@(?:本地模型|12306|高德地图|高德|小红书|点点|气象|攻略搜索|攻略|飞猪旅行|飞猪|校验器)/g;
  const segments: MentionSegment[] = [];
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    const index = match.index ?? 0;
    if (index > last) segments.push({ text: text.slice(last, index), mention: false });
    segments.push({ text: match[0], mention: true });
    last = index + match[0].length;
  }
  if (last < text.length) segments.push({ text: text.slice(last), mention: false });
  return segments;
}

export function describeCardItem(card: ToolCard, item: ToolCardItem): string {
  if (card.cardType === "rail") {
    const seat = item.seat && item.price ? `，${item.seat} ${item.price}` : item.price ? `，${item.price}` : "";
    return `${item.title}，${item.subtitle ?? ""}${seat}`.trim();
  }
  if (card.cardType === "rednote") return `“${item.title}”`;
  return [item.title, item.subtitle, item.meta, item.price].filter(Boolean).join(" · ");
}

/** Build a reply reference for a tool card or one of its rows. */
export function formatReplyQuote(card: ToolCard, item?: ToolCardItem, extra: { callId?: string; tool?: string } = {}): ReplyReference {
  const body = item ? describeCardItem(card, item) : card.headline;
  return {
    callId: extra.callId,
    tool: extra.tool,
    persona: card.persona,
    cardType: card.cardType,
    itemLabel: item?.title,
    summary: `${card.persona} · ${body}`.slice(0, 300),
  };
}

const DIRECT_TOOL_MENTION_RE = /@(12306|高德地图|高德|小红书|气象|点点|攻略搜索|攻略|飞猪旅行|飞猪)(?=$|[\s，,。；;！？!?\u4e00-\u9fffA-Za-z0-9])/g;
const PLANNER_MENTION_RE = /@(?:本地模型|旅程助手|旅行助手)(?=$|[\s，,。；;！？!?\u4e00-\u9fffA-Za-z0-9])/;
const DIRECT_ITINERARY_CUE_RE = /更新(?:到)?行程|采用到行程|改用这班|改用此项|加入行程|加到行程|改到行程|写入行程|放进行程|重排|修改行程|调整行程|整稿|生成完整行程|预算控制在|预算还是/;
const ORIGIN_PREFIX_RE = /^(?:出发地\s*[：:][^\r\n]+|当前默认出发地为[^。\r\n]*[。\r\n]+)\s*/;

/** True when a user message directly @mentions one single tool Bot without modifying the itinerary. */
export function isDirectToolQuery(text: string): boolean {
  const body = text.replace(ORIGIN_PREFIX_RE, "").trim();
  if (!body || PLANNER_MENTION_RE.test(body)) return false;
  const targets = new Set<string>();
  for (const match of body.matchAll(DIRECT_TOOL_MENTION_RE)) {
    const token = match[1];
    targets.add(
      token === "高德"
        ? "高德地图"
        : token === "攻略"
          ? "攻略搜索"
          : token === "飞猪"
            ? "飞猪旅行"
            : token,
    );
  }
  if (targets.size !== 1) return false;
  const cleaned = body.replace(/@(?:12306|高德地图|高德|小红书|气象|点点|攻略搜索|攻略|飞猪旅行|飞猪)/g, "").trim();
  if (!cleaned || DIRECT_ITINERARY_CUE_RE.test(cleaned)) return false;
  return true;
}

/** Build a reply reference summarizing multiple selected items on one tool card. */
export function formatBatchReplyQuote(
  card: ToolCard,
  items: ToolCardItem[],
  extra: { callId?: string; tool?: string } = {},
): ReplyReference {
  if (items.length <= 1) return formatReplyQuote(card, items[0], extra);
  const labels = items.map((item) => item.title).filter(Boolean);
  return {
    callId: extra.callId,
    tool: extra.tool,
    persona: card.persona,
    cardType: card.cardType,
    itemLabel: labels.slice(0, 3).join("、"),
    summary: `${card.persona} · 已选 ${items.length} 项：${labels.join("、")}`.slice(0, 300),
  };
}

/** Build the one-click "改用此项 / 采用到行程" prompt targeting the main planner model. */
export function adoptPromptForCard(card: ToolCard, item?: ToolCardItem): string {
  if (card.cardType === "mediation") {
    return card.mediation?.planningPrompt ?? "@本地模型 按以下「全员同行段 + 分头活动段」折中方案优化行程";
  }
  if (card.cardType === "diandian") {
    return item?.title && item.title !== "当地建议摘要"
      ? `@本地模型 参考点点这条建议「${item.title}」优化行程`
      : "@本地模型 参考点点这条当地攻略优化行程";
  }
  if (!item) return "@本地模型 采用此结果更新行程";
  if (card.cardType === "rail") return `@本地模型 改用这班车次（${item.title}）更新行程`;
  if (card.cardType === "flight") return `@本地模型 改用这班航班（${item.title} ${item.price ?? ""}）更新行程`.replace(/\s+/g, " ");
  if (card.cardType === "hotel") return `@本地模型 住宿选用「${item.title}」并重算预算与路线`;
  if (card.cardType === "guide") return `@本地模型 参考这条公开攻略「${item.title}」加入行程`;
  if (card.cardType === "rednote") return `@本地模型 采用这条攻略笔记「${item.title}」加入行程`;
  return `@本地模型 改用此项（${item.title}）更新行程`;
}

/** Build one consolidated multi-item prompt when batch-adopting checked items. */
export function adoptPromptForCardItems(card: ToolCard, items: ToolCardItem[]): string {
  if (items.length <= 1) return adoptPromptForCard(card, items[0]);
  const labels = items.map((item) => `「${item.title}」`).join("、");
  if (card.cardType === "hotel") {
    return `@本地模型 在以下备选酒店中择优安排住宿并同步更新预算：${labels}`;
  }
  if (card.cardType === "guide") {
    return `@本地模型 批量参考以下 ${items.length} 条公开攻略，结合其中景点与美食安排加入行程：${labels}`;
  }
  if (card.cardType === "rednote") {
    return `@本地模型 批量参考以下 ${items.length} 篇小红书攻略笔记，结合其中顺路景点与美食加入行程：${labels}`;
  }
  if (card.cardType === "diandian") {
    return `@本地模型 批量采纳以下 ${items.length} 条点点建议优化行程：${labels}`;
  }
  return `@本地模型 批量将以下 ${items.length} 项加入行程：${labels}`;
}

interface ToolProvenance {
  returned: boolean;
  adopted: boolean;
  validated: boolean;
  adoptedTrainCodes: string[];
}

/** Resolve 工具已返回 → 模型已采用 → 校验已通过 for one tool_result event. */
export function resolveToolProvenance(toolEvent: TraceEvent, validation?: TraceEvent): ToolProvenance {
  const returned = toolEvent.kind === "tool_result" && toolEvent.status !== "error";
  const callId = toolEvent.callId;
  const trains = validation?.adoptedTrains ?? [];
  const codes = new Set((toolEvent.toolCard?.items ?? []).map((item) => item.trainCode ?? item.title));
  const adoptedTrainCodes = trains
    .filter((train) => (callId && train.evidenceId === callId) || codes.has(train.trainCode))
    .map((train) => train.trainCode)
    .filter(Boolean);
  const adopted = returned && Boolean(
    (callId && validation?.adoptedCallIds?.includes(callId)) || adoptedTrainCodes.length,
  );
  const validated = adopted && Boolean(
    validation?.assessment?.evidence === "passed" ||
      (callId && validation?.validatedCallIds?.includes(callId)),
  );
  return { returned, adopted, validated, adoptedTrainCodes };
}

interface ChatRound {
  key: string;
  runId?: string;
  user?: ChatMessage;
  assistant: ChatMessage[];
  events: TraceEvent[];
  isLatest: boolean;
}

/**
 * Group messages and events into rounds. Each user message opens a round; events
 * carrying a runId attach to the round with that runId, otherwise to the latest round.
 */
export function groupIntoRounds(messages: ChatMessage[], events: TraceEvent[]): ChatRound[] {
  const rounds: ChatRound[] = [];
  for (const message of messages) {
    if (message.role === "user" || rounds.length === 0) {
      rounds.push({ key: message.id, runId: message.runId, user: message.role === "user" ? message : undefined, assistant: message.role === "user" ? [] : [message], events: [], isLatest: false });
    } else {
      const current = rounds[rounds.length - 1];
      current.assistant.push(message);
      current.runId ??= message.runId;
    }
  }
  if (rounds.length === 0 && events.length) rounds.push({ key: "round-0", assistant: [], events: [], isLatest: false });
  const byRun = new Map<string, ChatRound>();
  for (const round of rounds) if (round.runId) byRun.set(round.runId, round);
  for (const event of events) {
    const target = (event.runId && byRun.get(event.runId)) || rounds[rounds.length - 1];
    if (!target) continue;
    if (event.runId && !target.runId) {
      target.runId = event.runId;
      byRun.set(event.runId, target);
    }
    target.events.push(event);
  }
  if (rounds.length) rounds[rounds.length - 1].isLatest = true;
  return rounds;
}

const SECTION_LABELS: Record<string, string> = {
  return_rail: "返程车次",
  outbound_rail: "去程车次",
  transfer: "回站接驳",
  budget: "交通小计",
  lodging: "住宿",
  days: "逐日日程",
  itinerary: "当前行程",
};

export const pendingSectionLabel = (section: string) => SECTION_LABELS[section] ?? section;

export function inferPendingSectionsClient(query: string, replyTo?: ReplyReference | null): { sections: string[]; ack: string } {
  const text = `${query} ${replyTo?.summary ?? ""}`;
  const sections: string[] = [];
  if (/返程|回程|回来/.test(text) || (replyTo?.cardType === "rail" && !/去程/.test(text))) sections.push("return_rail", "transfer", "budget");
  else if (/去程|出发/.test(text)) sections.push("outbound_rail", "transfer", "budget");
  else if (replyTo?.cardType === "route") sections.push("transfer", "days", "budget");
  if (/住|酒店|民宿|客栈/.test(query)) sections.push("lodging", "budget");
  if (/预算|花费|费用/.test(query)) sections.push("budget");
  if (/景点|公园|博物馆|游览|第[一二两三四五六七八九十\d]+天|Day\s*\d+|调整顺序|移到|挪到|换成|去掉|加上|顺路|重排|互换|移除|延长|缩短|锁定已订/i.test(query)) sections.push("days");
  const unique = [...new Set(sections)];
  const final = unique.length ? unique : ["itinerary"];
  const labels = final.map(pendingSectionLabel).join("、");
  return { sections: final, ack: `已收到新要求。当前行程的${labels}已标为「重新查询中」，原有结果保留在历史消息里。` };
}

const railLegs = (itinerary: Itinerary) => itinerary.transport.filter((leg) => /高铁|动车|铁路|火车|rail|[GDCKTZ]\d{1,5}/i.test(`${leg.mode} ${leg.detail}`));
const describeLeg = (leg: Itinerary["transport"][number]) =>
  `${leg.from}→${leg.to}${leg.cost !== undefined ? `，¥${leg.cost}` : ""}`;

/** Client-side fallback when the backend did not emit an itinerary_diff event. */
export function computeItineraryDiffClient(previous: Itinerary | null, current: Itinerary | null): ItineraryDiff | null {
  if (!previous || !current) return null;
  const items: ItineraryDiff["items"] = [];
  const sections: string[] = [];
  const before = railLegs(previous);
  const after = railLegs(current);
  for (let index = 0; index < Math.max(before.length, after.length); index += 1) {
    const b = before[index] ? describeLeg(before[index]) : "未安排";
    const a = after[index] ? describeLeg(after[index]) : "已取消";
    if (a !== b) {
      const section = index === 0 && after.length > 1 ? "outbound_rail" : "return_rail";
      const label = section === "outbound_rail" ? "去程车次" : "返程车次";
      sections.push(section);
      items.push({ section, label, before: b, after: a, detail: `${label}：${b} → ${a}` });
    }
  }
  const sights = (it: Itinerary) => it.days.flatMap((day) => day.items.map((item) => item.title));
  const bs = sights(previous);
  const as = sights(current);
  if (bs.join("|") !== as.join("|")) {
    const added = as.filter((name) => !bs.includes(name));
    const removed = bs.filter((name) => !as.includes(name));
    sections.push("days");
    const parts = [added.length ? `新增 ${added.slice(0, 3).join("、")}` : "", removed.length ? `移除 ${removed.slice(0, 3).join("、")}` : ""].filter(Boolean);
    items.push({ section: "days", label: "日程安排", detail: parts.join("；") || "时段已重排" });
  }
  if (previous.estimatedCost !== current.estimatedCost) {
    sections.push("budget");
    const fmt = (value: number | null) => (value === null ? "待定" : `¥${value}`);
    items.push({ section: "budget", label: "费用小计", before: fmt(previous.estimatedCost), after: fmt(current.estimatedCost), detail: `预计总花费：${fmt(previous.estimatedCost)} → ${fmt(current.estimatedCost)}` });
  }
  if (!items.length) return null;
  return {
    headline: `已核验并更新当前行程（${items.slice(0, 3).map((item) => item.label).join("、")}）`,
    items,
    budgetBefore: previous.estimatedCost,
    budgetAfter: current.estimatedCost,
    changedSections: [...new Set(sections)],
  };
}

/** Whether a transport leg is affected by the pending sections. */
export function legPending(leg: Itinerary["transport"][number], index: number, total: number, sections: string[]): boolean {
  if (!sections.length) return false;
  if (sections.includes("itinerary")) return true;
  const rail = /高铁|动车|铁路|火车|rail|[GDCKTZ]\d{1,5}/i.test(`${leg.mode} ${leg.detail}`);
  if (rail && sections.includes("return_rail") && index === total - 1) return true;
  if (rail && sections.includes("outbound_rail") && index === 0) return true;
  return !rail && sections.includes("transfer");
}

interface BotRosterDef {
  id: string;
  name: string;
  mention: string;
  role: string;
  tone: ToolSpeakerPersona["badgeTone"];
}

const BOT_ROSTER_DEFS: readonly BotRosterDef[] = [
  { id: "model", name: "本地模型", mention: "@本地模型", role: "主控规划", tone: "purple" },
  { id: "rail", name: "12306", mention: "@12306", role: "铁路班次", tone: "blue" },
  { id: "map", name: "高德地图", mention: "@高德", role: "定位与路线", tone: "blue" },
  { id: "guide", name: "攻略搜索", mention: "@攻略", role: "公开攻略", tone: "blue" },
  { id: "flyai", name: "飞猪旅行", mention: "@飞猪", role: "机票与酒店", tone: "amber" },
  { id: "diandian", name: "点点", mention: "@点点", role: "本地攻略", tone: "purple" },
  { id: "rednote", name: "小红书", mention: "@小红书", role: "攻略笔记", tone: "amber" },
  { id: "weather", name: "气象", mention: "@气象", role: "天气预报", tone: "slate" },
  { id: "validator", name: "校验器", mention: "@校验器", role: "核验把关", tone: "purple" },
];

type RoundFeedItem =
  | { kind: "reasoning"; key: string; events: TraceEvent[] }
  | { kind: "handoff"; key: string; events: TraceEvent[] }
  | { kind: "agent_progress"; key: string; event: TraceEvent }
  | { kind: "tool_group"; key: string; persona: ToolSpeakerPersona; events: TraceEvent[] }
  | { kind: "bg_error"; key: string; persona: "点点" | "小红书"; event: TraceEvent }
  | { kind: "diff"; key: string; event: TraceEvent };

/**
 * Walk a round's events chronologically, merging consecutive reasoning steps, consecutive
 * local-model @handoffs, and consecutive tool_result cards from the same Bot persona.
 */
export function buildRoundFeed(events: TraceEvent[]): RoundFeedItem[] {
  const items: RoundFeedItem[] = [];
  for (const event of events) {
    if (event.kind === "llm_reasoning") {
      const last = items[items.length - 1];
      const nextIsPlanFollowup = event.thinkingSource !== "model";
      const prev = items[items.length - 2];
      // Avoid breaking an ongoing sequential same-Bot tool_group for synthetic plan notes.
      if (nextIsPlanFollowup && last?.kind === "tool_group") continue;
      if (nextIsPlanFollowup && last?.kind === "handoff" && prev?.kind === "tool_group") continue;
      if (last?.kind === "reasoning") {
        last.events.push(event);
      } else {
        items.push({ kind: "reasoning", key: `reason-${event.id}`, events: [event] });
      }
      continue;
    }
    if (event.kind === "tool_call" && !event.tool?.startsWith("local__") && (event.callSummary || event.tool)) {
      const personaName = event.targetPersona ?? toolSpeakerPersona(event.tool).name;
      const last = items[items.length - 1];
      if (last?.kind === "tool_group" && last.persona.name === personaName) {
        // Sequential follow-up query for the same Bot stays inside its merged group.
        continue;
      }
      if (last?.kind === "handoff") {
        last.events.push(event);
      } else {
        items.push({ kind: "handoff", key: `handoff-${event.id}`, events: [event] });
      }
      continue;
    }
    if (event.kind === "steer_received") {
      const detailText = event.detail?.trim() || "";
      if (!detailText || detailText === "收到新要求") {
        continue;
      }
      const last = items[items.length - 1];
      if (last?.kind === "agent_progress") {
        last.event = event;
      } else {
        items.push({ kind: "agent_progress", key: `progress-${event.id}`, event });
      }
      continue;
    }
    if (event.kind === "agent_progress") {
      const last = items[items.length - 1];
      if (last?.kind === "agent_progress") {
        last.event = event;
      } else {
        items.push({ kind: "agent_progress", key: `progress-${event.id}`, event });
      }
      continue;
    }
    if (event.kind === "tool_result" && event.toolCard) {
      const persona = toolSpeakerPersona(event.tool);
      const resolvedPersona = event.toolCard.persona || persona.name;
      if (event.mode === "background_enrichment") {
        for (let i = items.length - 1; i >= 0; i -= 1) {
          const existing = items[i];
          if (existing.kind === "bg_error" && existing.persona === resolvedPersona) {
            items.splice(i, 1);
          }
        }
      }
      const last = items[items.length - 1];
      const prev = items[items.length - 2];
      if (last?.kind === "tool_group" && last.persona.name === persona.name) {
        last.events.push(event);
      } else if (
        last?.kind === "handoff" &&
        prev?.kind === "tool_group" &&
        prev.persona.name === persona.name &&
        last.events.every((call) => (call.targetPersona ?? toolSpeakerPersona(call.tool).name) === persona.name)
      ) {
        // Coalesce repeated same-Bot sequential call+result chains into one collapsible Bot card.
        items.pop();
        prev.events.push(event);
      } else {
        items.push({
          kind: "tool_group",
          key: `tool-group-${event.id}`,
          persona: { ...persona, name: resolvedPersona },
          events: [event],
        });
      }
      continue;
    }
    if (
      event.kind === "tool_result" &&
      !event.toolCard &&
      event.mode === "background_enrichment" &&
      event.status === "error"
    ) {
      const bgPersona = event.targetPersona || toolSpeakerPersona(event.tool).name;
      if (bgPersona === "点点" || bgPersona === "小红书") {
        for (let i = items.length - 1; i >= 0; i -= 1) {
          const existing = items[i];
          if (existing.kind === "bg_error" && existing.persona === bgPersona) {
            items.splice(i, 1);
          }
        }
        items.push({ kind: "bg_error", key: `bg-err-${event.id}`, persona: bgPersona, event });
      }
      continue;
    }
    if (event.kind === "itinerary_diff" && event.diff) {
      items.push({ kind: "diff", key: `diff-${event.id}`, event });
    }
  }
  return items;
}

/** Pick the adopted result in a merged Bot group, or fall back to its latest result. */
export function selectLeadToolResult(events: TraceEvent[], validation?: TraceEvent): TraceEvent {
  const adopted = events.find((event) => resolveToolProvenance(event, validation).adopted);
  return adopted ?? events[events.length - 1];
}

interface ActiveWorkerInfo {
  persona: string;
  role: string;
  tone: ToolSpeakerPersona["badgeTone"];
  task: string;
  preview?: string;
  elapsedMs: number;
  isBackground?: boolean;
}

function latestRunEvents(events: TraceEvent[]): TraceEvent[] {
  let start = 0;
  for (let index = events.length - 1; index >= 0; index -= 1) {
    if (events[index].kind === "run_start") {
      start = index;
      break;
    }
  }
  return events.slice(start);
}

/** Derive which Bot/model is actively working right now while a run is in flight. */
export function deriveActiveWorker({
  events,
  runProgress,
  streamingThinking,
  streamingAnswer,
  isSending,
  elapsedMs,
  backgroundEnrichment,
}: {
  events: TraceEvent[];
  runProgress: TraceEvent | null;
  streamingThinking: string;
  streamingAnswer: string;
  isSending: boolean;
  elapsedMs: number;
  backgroundEnrichment?: BackgroundEnrichmentState | null;
}): ActiveWorkerInfo | null {
  if (!isSending) {
    if (backgroundEnrichment?.status === "running") {
      const activePersona = backgroundEnrichment.active_persona || "点点";
      const inferred = toolSpeakerPersona(backgroundEnrichment.active_tool ?? undefined);
      const tone =
        activePersona === "小红书"
          ? "amber"
          : activePersona === "点点"
            ? "purple"
            : inferred.badgeTone;
      return {
        persona: activePersona,
        role: "后台攻略补充",
        tone,
        task: backgroundEnrichment.label || `${activePersona}正在后台补充攻略`,
        elapsedMs: backgroundEnrichment.elapsed_ms ?? 0,
        isBackground: true,
      };
    }
    return null;
  }
  const elapsed = Math.max(elapsedMs, runProgress?.latencyMs ?? 0);
  if (runProgress?.phase === "cancelling") {
    return {
      persona: "Agent",
      role: "运行控制",
      tone: "slate",
      task: runProgress.label || "正在等待服务端确认停止",
      elapsedMs: elapsed,
    };
  }
  if (streamingAnswer.trim()) {
    return {
      persona: "本地模型",
      role: "主控规划",
      tone: "purple",
      task: runProgress?.phase === "itinerary" ? "正文已生成，正在整理行程结构" : "正在撰写完整回答",
      elapsedMs: elapsed,
    };
  }
  if (streamingThinking.trim() || runProgress?.phase === "thinking") {
    return {
      persona: "本地模型",
      role: "主控规划",
      tone: "purple",
      task: "正在深度推理规划步骤",
      preview: streamingThinking.trim() || undefined,
      elapsedMs: elapsed,
    };
  }
  const roundEvents = latestRunEvents(events);
  const completedCallIds = new Set(
    roundEvents.filter((event) => event.kind === "tool_result" && event.callId).map((event) => event.callId!),
  );
  const inflightCall = [...roundEvents]
    .reverse()
    .find(
      (event) =>
        event.kind === "tool_call" &&
        (!event.callId || !completedCallIds.has(event.callId)) &&
        !roundEvents
          .slice(roundEvents.lastIndexOf(event) + 1)
          .some((later) => later.kind === "tool_result" && later.tool === event.tool),
    );
  const activeTool = inflightCall?.tool ?? runProgress?.activeTool ?? runProgress?.tool;
  if (inflightCall || runProgress?.phase === "tool_call") {
    const persona = toolSpeakerPersona(activeTool);
    const task =
      inflightCall?.callSummary ||
      humanizeProgressLabel(runProgress?.label, activeTool) ||
      toolDisplayLabel(activeTool) ||
      "正在查询实时资料";
    return {
      persona: inflightCall?.targetPersona || persona.name,
      role: persona.role,
      tone: persona.badgeTone,
      task,
      elapsedMs: elapsed,
    };
  }
  if (runProgress?.phase === "validating") {
    return {
      persona: "校验器",
      role: "核验把关",
      tone: "purple",
      task: humanizeProgressLabel(runProgress.label, runProgress.activeTool) || "正在核验车次与路线事实",
      elapsedMs: elapsed,
    };
  }
  const humanized = humanizeProgressLabel(runProgress?.label, runProgress?.activeTool);
  return {
    persona: "本地模型",
    role: "主控规划",
    tone: "purple",
    task: humanized || "正在统筹规划进度",
    elapsedMs: elapsed,
  };
}

export interface BotRosterEntry {
  id: string;
  name: string;
  mention: string;
  role: string;
  tone: ToolSpeakerPersona["badgeTone"];
  status: "working" | "done" | "skipped" | "error" | "idle";
  callsCount: number;
  totalLatencyMs: number;
  summary: string;
}

/** Build live status rows for every collaborator Bot shown in the right sidebar. */
export function deriveBotRoster(
  events: TraceEvent[],
  activeWorker: ActiveWorkerInfo | null,
  isSending: boolean,
  backgroundEnrichment?: BackgroundEnrichmentState | null,
): BotRosterEntry[] {
  const roundEvents = latestRunEvents(events);
  const byName = new Map<
    string,
    { calls: number; errors: number; skipped: number; latency: number; lastSummary?: string }
  >();
  const touch = (name: string) => {
    let row = byName.get(name);
    if (!row) {
      row = { calls: 0, errors: 0, skipped: 0, latency: 0 };
      byName.set(name, row);
    }
    return row;
  };

  for (const event of roundEvents) {
    if (event.kind === "llm_reasoning" || event.kind === "llm_response") {
      const row = touch("本地模型");
      if (event.kind === "llm_reasoning") {
        row.calls += 1;
        row.latency += event.latencyMs ?? 0;
        row.lastSummary = event.text ? event.text.slice(0, 42) : "已完成调度思考";
      }
    } else if (event.kind === "tool_result") {
      const persona = toolSpeakerPersona(event.tool);
      const name = event.toolCard?.persona || persona.name;
      const row = touch(name);
      row.calls += 1;
      row.latency += event.latencyMs ?? 0;
      if (event.code === "RESEARCH_TIMEOUT" || event.detail === "RESEARCH_TIMEOUT") {
        row.skipped += 1;
        row.lastSummary = "超时已自动跳过，不影响车次与地图出图";
      } else if (event.status === "error") {
        row.errors += 1;
        row.lastSummary = event.detail || "查询未返回可用结果";
      } else {
        row.lastSummary = event.toolCard?.headline || toolDisplayLabel(event.tool) || "已返回结果";
      }
    } else if (
      event.kind === "agent_progress" &&
      event.tool &&
      (event.code === "RESEARCH_TIMEOUT" || event.detail?.includes("自动跳过"))
    ) {
      const persona = toolSpeakerPersona(event.tool);
      const row = touch(persona.name);
      row.skipped += 1;
      row.lastSummary = event.detail || "超时已自动跳过，不影响车次与地图出图";
    } else if (event.kind === "output_validated" || event.kind === "itinerary_diff") {
      const row = touch("校验器");
      row.calls += 1;
      row.lastSummary =
        event.kind === "itinerary_diff"
          ? event.diff?.headline || "已生成改动摘要"
          : event.assessment?.evidence === "passed"
            ? "证据与行程核验通过"
            : "完成一轮核验检查";
    }
  }

  const rows: BotRosterEntry[] = BOT_ROSTER_DEFS.map((def) => {
    const bgWorking = Boolean(
      backgroundEnrichment?.status === "running" && backgroundEnrichment.active_persona === def.name,
    );
    const isWorking =
      Boolean((isSending || backgroundEnrichment?.status === "running") && activeWorker?.persona === def.name) ||
      bgWorking;
    const stats = byName.get(def.name);
    if (isWorking) {
      return {
        ...def,
        status: "working",
        callsCount: stats?.calls ?? 0,
        totalLatencyMs: bgWorking ? (backgroundEnrichment?.elapsed_ms ?? 0) : (activeWorker?.elapsedMs ?? 0),
        summary:
          (bgWorking ? backgroundEnrichment?.label : activeWorker?.task) ??
          `${def.name}正在后台补充攻略`,
      };
    }
    if (stats && (stats.calls > 0 || stats.skipped > 0)) {
      const status =
        stats.skipped > 0 && stats.errors + stats.skipped >= stats.calls
          ? "skipped"
          : stats.errors > 0 && stats.errors === stats.calls
            ? "error"
            : "done";
      return {
        ...def,
        status,
        callsCount: stats.calls,
        totalLatencyMs: stats.latency,
        summary: stats.lastSummary ?? `已响应 ${stats.calls} 次`,
      };
    }
    return {
      ...def,
      status: "idle",
      callsCount: 0,
      totalLatencyMs: 0,
      summary: "待命，可 @ 提及指派",
    };
  });

  // Include dynamic external personas (e.g. 航班查询 / 住宿查询) if they participated.
  for (const [name, stats] of byName.entries()) {
    if (BOT_ROSTER_DEFS.some((def) => def.name === name)) continue;
    const isWorking = Boolean(isSending && activeWorker?.persona === name);
    rows.push({
      id: `dyn-${name}`,
      name,
      mention: `@${name}`,
      role: "扩展协作",
      tone: "slate",
      status: isWorking ? "working" : stats.errors > 0 && stats.errors === stats.calls ? "error" : "done",
      callsCount: stats.calls,
      totalLatencyMs: stats.latency,
      summary: (isWorking ? activeWorker?.task : stats.lastSummary) ?? `已响应 ${stats.calls} 次`,
    });
  }
  return rows;
}

const GUIDE_CATEGORY_LABELS: Record<GuideHighlight["category"], string> = {
  booking: "预约提醒",
  tip: "避坑提醒",
  food: "顺路美食",
  spot: "玩法推荐",
};

export function guideCategoryLabel(category: GuideHighlight["category"]): string {
  return GUIDE_CATEGORY_LABELS[category] ?? "玩法推荐";
}

function classifyGuideCategory(text: string): GuideHighlight["category"] {
  if (/预约|门票|免票|售罄|闭馆|周一|提前订|抢票|实名/.test(text)) return "booking";
  if (/避坑|注意|别去|不要|谨慎|排队|踩雷|骗|黑车|收费|错峰/.test(text)) return "tip";
  if (/餐馆|餐厅|茶馆|评弹|美食|小吃|面馆|小笼|鳜鱼|松鹤楼|得月楼|咖啡|甜品|酒楼|老字号|早茶|午饭|晚饭/.test(text)) {
    return "food";
  }
  return "spot";
}

/** Derive deduplicated non-destructive guide highlights from background/tool events (up to 6). */
export function deriveGuideHighlights(events: TraceEvent[]): GuideHighlight[] {
  const result: GuideHighlight[] = [];
  const seen = new Set<string>();
  const ordered = [...events].reverse();

  for (const event of ordered) {
    if (event.kind === "tool_result" && event.guideHighlights?.length) {
      for (const hl of event.guideHighlights) {
        const key = hl.title.trim();
        if (!key || seen.has(key)) continue;
        seen.add(key);
        result.push({
          ...hl,
          callId: hl.callId ?? event.callId,
        });
        if (result.length >= 6) return result;
      }
    }
  }

  for (const event of ordered) {
    if (event.kind !== "tool_result" || !event.toolCard) continue;
    const card = event.toolCard;
    if (card.cardType !== "rednote" && card.cardType !== "diandian") continue;
    const persona = card.persona || (card.cardType === "rednote" ? "小红书" : "点点");
    for (const [idx, item] of (card.items ?? []).entries()) {
      const title = (item.title || "").trim();
      const summary = (item.subtitle || card.headline || title).trim();
      if (!title || title === "当地建议摘要" || seen.has(title)) continue;
      seen.add(title);
      const category = classifyGuideCategory(`${title} ${summary}`);
      const adoptLabel = title.slice(0, 20);
      result.push({
        id: `hl-fallback-${event.callId ?? event.id}-${idx}`,
        callId: event.callId,
        persona,
        category,
        title: title.slice(0, 36),
        summary: summary.slice(0, 110),
        adoptable: category === "food" || category === "spot",
        adoptLabel,
      });
      if (result.length >= 6) return result;
    }
  }
  return result;
}

/** Build the localized P4-ready prompt when clicking 「并入行程」 on a highlight card. */
export function adoptPromptForHighlight(highlight: GuideHighlight): string {
  if (highlight.adoptable && (highlight.adoptLabel || highlight.title)) {
    const label = (highlight.adoptLabel || highlight.title).trim();
    return `@本地模型 把「${label}」加入行程`;
  }
  return `@本地模型 参考${highlight.persona}这条提醒优化行程`;
}

function haversineMeters(lat1: number, lng1: number, lat2: number, lng2: number): number {
  const rad = Math.PI / 180;
  const dPhi = (lat2 - lat1) * rad;
  const dLam = (lng2 - lng1) * rad;
  const a =
    Math.sin(dPhi / 2) ** 2 +
    Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(dLam / 2) ** 2;
  return Math.max(0, Math.round(2 * 6_371_000 * Math.asin(Math.min(1, Math.sqrt(a)))));
}

/** Detect whether pasted composer text contains a Rednote share link/token. */
export function detectRednoteShareText(text: string): boolean {
  const raw = (text || "").trim();
  if (!raw) return false;
  return /xhslink\.com|xiaohongshu\.com|打开【?小红书】?|复制本条信息/i.test(raw);
}

/** Compute an immediate client-side route proximity badge when coordinates or stop names overlap. */
export function computeClientCardProximity(
  item: Pick<ToolCardItem, "title" | "subtitle" | "detail" | "geo" | "proximity">,
  itinerary?: Pick<Itinerary, "days" | "mapPlaces"> | null,
): RouteProximityBadge | undefined {
  if (item.proximity) return item.proximity;
  if (!itinerary) return undefined;

  const anchors: { dayIndex: number; name: string; latitude: number; longitude: number }[] = [];
  const placeByName = new Map<string, { latitude: number; longitude: number }>();
  for (const place of itinerary.mapPlaces ?? []) {
    if (place.name && place.geo) {
      placeByName.set(place.name.toLowerCase(), place.geo);
    }
  }
  itinerary.days.forEach((day, dayIndex) => {
    for (const stop of day.items) {
      if (stop.kind && ["transport", "transit", "commute", "rail", "flight"].includes(stop.kind.toLowerCase())) {
        continue;
      }
      const cleanTitle = stop.title.replace(/^(?:前往|到达|游览|打卡|晚餐与返回|返回|入住)\s*/, "").trim();
      const geo = stop.geo ?? placeByName.get(cleanTitle.toLowerCase());
      if (geo && cleanTitle && !cleanTitle.includes("自选")) {
        anchors.push({ dayIndex, name: cleanTitle, latitude: geo.latitude, longitude: geo.longitude });
      }
    }
  });
  if (anchors.length === 0) return undefined;

  const blob = `${item.title} ${item.subtitle ?? ""} ${item.detail ?? ""}`;
  let geo = item.geo;
  if (!geo) {
    const low = blob.toLowerCase();
    for (const place of itinerary.mapPlaces ?? []) {
      if (place.name && place.name.length >= 2 && low.includes(place.name.toLowerCase())) {
        geo = place.geo;
        break;
      }
    }
  }

  if (geo) {
    let best: { dayIndex: number; name: string; distanceM: number } | undefined;
    for (const anchor of anchors) {
      const distanceM = haversineMeters(geo.latitude, geo.longitude, anchor.latitude, anchor.longitude);
      if (!best || distanceM < best.distanceM) {
        best = { dayIndex: anchor.dayIndex, name: anchor.name, distanceM };
      }
    }
    if (best) {
      const distStr = best.distanceM < 1000 ? `${best.distanceM}m` : `${(best.distanceM / 1000).toFixed(1)}km`;
      if (best.distanceM <= 1200) {
        return {
          dayIndex: best.dayIndex,
          anchorName: best.name,
          distanceM: best.distanceM,
          tier: "on_route",
          label:
            best.distanceM < 80
              ? `就在 Day ${best.dayIndex + 1} ${best.name} 附近 · 顺路`
              : `距 Day ${best.dayIndex + 1} ${best.name} ${distStr} · 顺路`,
        };
      }
      if (best.distanceM <= 3000) {
        return {
          dayIndex: best.dayIndex,
          anchorName: best.name,
          distanceM: best.distanceM,
          tier: "nearby",
          label: `距 Day ${best.dayIndex + 1} ${best.name} ${distStr} · 较近`,
        };
      }
      return {
        dayIndex: best.dayIndex,
        anchorName: best.name,
        distanceM: best.distanceM,
        tier: "detour",
        label: `距 Day ${best.dayIndex + 1} ${best.name} ${distStr} · 偏离主线`,
      };
    }
  }

  for (const anchor of anchors) {
    if (anchor.name.length >= 2 && blob.includes(anchor.name)) {
      return {
        dayIndex: anchor.dayIndex,
        anchorName: anchor.name,
        distanceM: 50,
        tier: "on_route",
        label: `就在 Day ${anchor.dayIndex + 1} ${anchor.name} 附近 · 顺路`,
      };
    }
  }
  return undefined;
}
