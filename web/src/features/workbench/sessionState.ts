import { api } from "../../lib/api.ts";
import type { RunRecord } from "../../lib/api.ts";
import { findDestinationScenery, sceneryCredit, sceneryImage } from "../../lib/scenery.ts";
import type { ChatMessage, ReplayPayload } from "../../types";
import { toolDisplayLabel, toolResultLabels } from "../../lib/toolLabel.ts";

export function destinationPresentation(record: RunRecord, destination: string) {
  const remoteImage = record.destination_images?.[0];
  const localPhoto = findDestinationScenery(destination);
  return {
    image: remoteImage ?? (localPhoto
      ? sceneryImage(localPhoto, 1280)
      : destination ? api.destinationImage(destination) : null),
    label: remoteImage
      ? "来自小红书搜索结果"
      : localPhoto ? `${localPhoto.label} · 历史实拍` : "来自 Wikimedia Commons 目的地图片",
    credit: !remoteImage && localPhoto ? sceneryCredit(localPhoto) : null,
  };
}

export function appendFinalAssistantMessage(
  messages: ChatMessage[],
  answer: string | null | undefined,
  runId: string,
  createdAt: string,
): ChatMessage[] {
  if (
    !answer?.trim() ||
    messages.some(
      (message) => message.role === "assistant" && message.content === answer,
    )
  ) {
    return messages;
  }
  return [
    ...messages,
    {
      id: `answer-${runId}`,
      role: "assistant",
      content: answer,
      createdAt,
      runId,
    },
  ];
}

export function terminalFallbackAnswer(record: RunRecord): string | null {
  if (record.answer?.trim()) return record.answer;
  if (
    ![
      "failed",
      "timeout",
      "budget",
      "budget_exceeded",
      "cancelled",
      "max_steps",
      "loop_detected",
      "replan_limit",
    ].includes(record.status)
  )
    return null;
  const events = record.events ?? [];
  const succeeded = toolResultLabels(events, "success");
  const failed = toolResultLabels(events, "error");
  const switched = events.find(event => event.kind === "model_fallback");
  const localTimeout = events.find(event => event.kind === "llm_attempt" && event.phase === "local_soft_timeout");
  const initialModel = localTimeout?.model ?? events.find(event => event.kind === "run_start")?.model;
  const waited = localTimeout?.latencyMs === undefined ? "" : `（${Math.round(localTimeout.latencyMs / 1000)} 秒）`;
  const step = localTimeout && events.slice(0, events.indexOf(localTimeout)).reverse()
    .find(event => event.kind === "llm_request")?.step;
  const transition = switched?.model && localTimeout
    ? `${step === undefined ? "" : `第 ${step} 步，`}本地模型 ${initialModel ?? "Ollama"} 达到等待上限${waited}，已切换到 ${switched.model}。`
    : switched?.model ? `模型已从 ${initialModel ?? "本地模型"} 切换到 ${switched.model}。` : "";
  const reason =
    record.error ||
    (record.status === "timeout"
      ? "运行超时"
      : record.status === "cancelled"
        ? "运行已停止"
        : "运行在提交行程前中断");
  const failure = reason.replace(
    /模型服务拒绝本次请求（HTTP 400），请核对模型名称与接口配置/,
    "模型服务拒绝了请求（HTTP 400），运行记录中没有更具体的拒绝说明",
  );
  return [
    "这次规划在生成完整行程前中断，目前没有可确认的最终方案。",
    succeeded.length
      ? `已完成步骤：${succeeded.join("、")}。`
      : "尚未取得可展示的工具结果。",
    failed.length ? `未完成步骤：${failed.join("、")}。` : "",
    transition,
    `中断原因：${switched?.model ? `${switched.model} 接手后，` : ""}${failure}。已有工具信息尚未整理成经过校验的行程。`,
  ]
    .filter(Boolean)
    .join("\n\n");
}

function createSessionId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function")
    return `session-${crypto.randomUUID()}`;
  return `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function createEmptyPayload(): ReplayPayload {
  return {
    session: {
      id: createSessionId(),
      title: "新的旅行计划",
      preview: "告诉我你想去哪里，开始规划行程",
      updatedAt: "刚刚",
      status: "idle",
    },
    messages: [],
    itinerary: null,
    itineraryStatus: null,
    events: [],
  };
}

const ACTIVE_SESSION_STORAGE_KEY = "travel_active_session_id";

export function isPageReload(): boolean {
  try {
    const entry = window.performance?.getEntriesByType?.("navigation")?.[0] as
      | PerformanceNavigationTiming
      | undefined;
    return entry?.type === "reload";
  } catch {
    return false;
  }
}

export function readActiveSessionId(): string | null {
  try {
    return window.sessionStorage.getItem(ACTIVE_SESSION_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function rememberActiveSessionId(sessionId: string | null): void {
  try {
    if (sessionId) window.sessionStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, sessionId);
    else window.sessionStorage.removeItem(ACTIVE_SESSION_STORAGE_KEY);
  } catch {
    // Ignore storage unavailability in restricted browser contexts.
  }
}

export const isInternalPlannerMessage = (message: ChatMessage) =>
  /^(执行计划|以下信息尚未获取|系统已执行必查资料)/.test(message.content.trim());
export const formatSessionTime = (value?: string | null): string => {
  if (!value) return "历史会话";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "历史会话";
  return date.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
};
