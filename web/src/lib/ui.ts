import type { RunStatus } from "../types";

export const isRetryRequest = (query: string) => /^(?:请)?(?:重试|再试|重新生成|重新规划|重新执行)(?:一次)?[。.!！]?$/.test(query.trim());

export function travelSessionTitle(query: string, destination: string, days = 0): string {
  if (destination.trim()) return `${destination.trim()} · ${days > 0 ? `${days} 天` : ""}旅行计划`;
  const cleaned = query.replace(/(?:@(?:本地模型|12306|高德地图|高德|小红书|点点|气象|校验器|旅行助手|旅程助手)\s*)+/g, "").trim();
  return (cleaned || query.trim()).slice(0, 80) || "旅行计划";
}

export function formatSessionListTitle(
  session: { title?: string; destination?: string | null; days?: number | null },
  cleanTitle?: string,
): string {
  const dest = session.destination?.trim();
  if (dest) {
    return session.days && session.days > 0 ? `${dest} · ${session.days} 天` : `${dest} 行程`;
  }
  const fallback = (cleanTitle ?? session.title ?? "").trim();
  return fallback.slice(0, 80) || "未命名会话";
}

export function statusFromApi(status: string): RunStatus {
  if (status === "timeout") return "timeout";
  if (status === "failed") return "failed";
  if (status === "budget" || status === "budget_exceeded") return "budget";
  if (["max_steps", "loop_detected", "replan_limit"].includes(status)) return "stopped";
  if (status === "cancelled") return "cancelled";
  if (status === "queued" || status === "running" || status === "cancelling" || status === "waiting_approval") return "running";
  if (status === "submitted" || status === "finished" || status === "replayed") return "submitted";
  if (status === "idle") return "idle";
  return "failed";
}

export function filterSessions<T extends { title?: string; destination?: string | null; session_id: string }>(sessions: T[], query: string): T[] {
  const normalizedQuery = query.trim().toLocaleLowerCase("zh-CN");
  if (!normalizedQuery) return sessions;
  return sessions.filter((session) =>
    `${session.destination ?? ""} ${session.title ?? ""} ${session.session_id}`.toLocaleLowerCase("zh-CN").includes(normalizedQuery),
  );
}

export function shouldSubmitMessage(event: { key: string; shiftKey: boolean; isComposing: boolean; keyCode?: number }): boolean {
  return event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229;
}
