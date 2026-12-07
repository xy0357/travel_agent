import {
  CalendarDays,
  CloudSun,
  Compass,
  MapPin,
  Sparkles,
  TrainFront,
} from "lucide-react";
import type { RunStatus } from "../../types";

export const sessionBadgeIcons = [
  MapPin,
  Compass,
  TrainFront,
  CalendarDays,
  Sparkles,
  CloudSun,
];

export function sessionBadgeIndex(sessionId: string): number {
  return (
    Array.from(sessionId).reduce(
      (hash, character) => (hash * 31 + character.charCodeAt(0)) >>> 0,
      7,
    ) % 12
  );
}

export function StatusPill({
  status,
  partial = false,
  label,
  incomplete = false,
}: {
  status: RunStatus;
  partial?: boolean;
  label?: string;
  incomplete?: boolean;
}) {
  const copy: Record<RunStatus, string> = {
    idle: "待开始",
    submitted: incomplete ? "待补全" : "已完成",
    running: "运行中",
    failed: "失败",
    timeout: "已超时",
    budget: partial ? "部分完成" : "预算中断",
    stopped: partial ? "部分完成" : "规划中断",
    cancelled: "已停止",
  };
  return (
    <span
      className={`status-pill status-${status} ${incomplete ? "status-incomplete" : ""}`}
    >
      <span className="status-dot" />
      {label ?? copy[status]}
    </span>
  );
}
