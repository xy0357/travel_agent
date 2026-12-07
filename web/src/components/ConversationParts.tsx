import { lazy } from "react";
import {
  Activity,
  AlertTriangle,
  Check,
  Compass,
  Database,
  FileCheck2,
  GitBranch,
  ListChecks,
  MessageCircle,
  RotateCcw,
  Sparkles,
  Zap,
} from "lucide-react";
import { AsyncPanel } from "./AsyncPanel";
import type { EventKind, TraceEvent } from "../types";
import { toolDisplayLabel } from "../lib/toolLabel";

const MarkdownContent = lazy(() => import("./MarkdownContent"));

const eventIcons: Partial<Record<EventKind, typeof Activity>> = {
  run_start: Zap,
  plan_created: GitBranch,
  plan_step_update: GitBranch,
  context_assembled: Database,
  tools_trimmed: Database,
  llm_request: Sparkles,
  llm_response: MessageCircle,
  tool_call: Compass,
  tool_result: Check,
  coverage_check: ListChecks,
  guard_trigger: AlertTriangle,
  replan: RotateCcw,
  dependency_warning: AlertTriangle,
  memory_loaded: Database,
  memory_hit: Database,
  memory_persisted: FileCheck2,
  memory_write_scheduled: FileCheck2,
  memory_write: FileCheck2,
  output_validated: FileCheck2,
  run_progress: Activity,
  run_heartbeat: Activity,
  run_end: Check,
};

export function MarkdownAnswer({ content }: { content: string }) {
  return <div className="answer-copy"><AsyncPanel label="回答"><MarkdownContent content={content} /></AsyncPanel></div>;
}

const conversationEventKinds = new Set<EventKind>([
  "run_start", "plan_created", "tool_result", "guard_trigger", "replan",
  "llm_attempt", "model_fallback", "output_validated", "run_end",
]);

export function EventTimeline({ events, children }: { events: TraceEvent[]; children?: React.ReactNode }) {
  const updates = events.filter(event => conversationEventKinds.has(event.kind));
  if (!updates.length && !children) return null;
  return (
    <section className="timeline-section" aria-label="执行进度">
      <h2>执行进度</h2>
      <ol className="timeline">
        {updates.map((event) => {
          const Icon = eventIcons[event.kind] ?? Activity;
          const tool = toolDisplayLabel(event.tool);
          const title = event.kind === "tool_result" && tool
            ? `${event.status === "error" ? "未完成" : "已完成"} · ${tool}` : event.label;
          return (
            <li className={`timeline-event event-${event.status}`} key={event.id}>
              <span className="event-icon" aria-hidden="true"><Icon size={14} /></span>
              <span className="event-main">
                <span className="event-title-row"><strong>{title}</strong>{event.latencyMs ? <span className="event-time">{formatElapsed(event.latencyMs)}</span> : null}</span>
                {event.kind === "guard_trigger" && event.detail && <span className="event-detail">{event.detail}</span>}
                {/* 停止不能只说"运行结束"：失败时告诉用户为什么停、下一步补什么。 */}
                {event.kind === "run_end" && event.nextStep && event.stopReason !== "done" && (
                  <span className="event-detail">{event.nextStep}</span>
                )}
              </span>
            </li>
          );
        })}
      </ol>
      {children}
    </section>
  );
}

export function formatElapsed(ms: number): string {
  const safeMs = Math.max(0, ms);
  const totalSeconds = Math.floor(safeMs / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return minutes > 0
    ? `${minutes}:${String(seconds).padStart(2, "0")}`
    : `${seconds}.${String(Math.floor((safeMs % 1000) / 100))}s`;
}
