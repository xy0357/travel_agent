import { AtSign, RotateCcw } from "lucide-react";
import type { Itinerary, ReplyReference, ToolCard, ToolCardItem, TraceEvent } from "../types";
import type { AddWishlistInput } from "../features/workbench/useWishlist";
import { adoptPromptForCard, adoptPromptForCardItems, formatBatchReplyQuote, formatReplyQuote } from "../lib/groupChat";
import type { BotRosterEntry } from "../lib/groupChat";
import { toolSpeakerPersona } from "../lib/toolLabel";
import { BotAvatar, ToolCardBody } from "./GroupChatFeed";
import { WorkbenchDialog } from "./WorkbenchDialog";

export function MemberMessagesDialog({
  member,
  events,
  itinerary,
  runId,
  itineraryRunId,
  isOffline = false,
  wishlistNames,
  onClose,
  onMention,
  onReply,
  onAdopt,
  pendingAdoptKeys,
  isFirstRunRunning = false,
  onAddToWishlist,
  onRetryEnrichment,
}: {
  member: BotRosterEntry;
  events: TraceEvent[];
  itinerary?: Itinerary | null;
  runId?: string | null;
  itineraryRunId?: string | null;
  isOffline?: boolean;
  wishlistNames?: Set<string>;
  onClose: () => void;
  onMention: (mention: string) => void;
  onReply: (ref: ReplyReference) => void;
  onAdopt?: (ref: ReplyReference, prompt: string) => void;
  pendingAdoptKeys?: ReadonlySet<string>;
  isFirstRunRunning?: boolean;
  onAddToWishlist?: (input: AddWishlistInput) => void;
  onRetryEnrichment?: (persona: "点点" | "小红书", runId?: string) => void;
}) {
  const latestValidation = [...events].reverse().find((ev) => ev.kind === "output_validated");
  const memberEvents = events.filter((ev) => {
    if (ev.kind === "tool_result" && ev.toolCard) {
      const resolvedName = ev.toolCard.persona || toolSpeakerPersona(ev.tool).name;
      return resolvedName === member.name;
    }
    if (
      (ev.kind === "agent_progress" || (ev.kind === "tool_result" && !ev.toolCard)) &&
      ev.mode === "background_enrichment" &&
      ev.status === "error"
    ) {
      const targetName = ev.targetPersona || (ev.tool ? toolSpeakerPersona(ev.tool).name : "");
      if (targetName) return targetName === member.name;
      if (member.name === "小红书" || member.name === "点点") {
        const isRednote = /小红书|rednote/i.test(`${ev.tool ?? ""}${ev.detail ?? ""}${ev.label ?? ""}`);
        return member.name === "小红书" ? isRednote : !isRednote;
      }
      return false;
    }
    if (member.name === "校验器") {
      return ev.kind === "itinerary_diff" || ev.kind === "output_validated";
    }
    return false;
  });

  const emitReply = (card: ToolCard, item?: ToolCardItem, ev?: TraceEvent) => {
    onReply(
      formatReplyQuote(card, item, {
        callId: ev?.callId,
        tool: ev?.tool,
      }),
    );
    onClose();
  };

  const emitAdopt = onAdopt
    ? (card: ToolCard, item?: ToolCardItem, ev?: TraceEvent) => {
        const ref = formatReplyQuote(card, item, {
          callId: ev?.callId,
          tool: ev?.tool,
        });
        onAdopt(ref, adoptPromptForCard(card, item));
        onClose();
      }
    : undefined;

  const emitAdoptMany = onAdopt
    ? (card: ToolCard, chosen: ToolCardItem[], ev?: TraceEvent) => {
        const ref = formatBatchReplyQuote(card, chosen, {
          callId: ev?.callId,
          tool: ev?.tool,
        });
        onAdopt(ref, adoptPromptForCardItems(card, chosen));
        onClose();
      }
    : undefined;

  return (
    <WorkbenchDialog title={`${member.name} · ${member.role}`} onClose={onClose}>
      <div className="member-dialog-shell">
        <div className="member-dialog-header">
          <div className="member-dialog-identity">
            <BotAvatar persona={member.name} tone={member.tone} />
            <div>
              <strong>{member.name}</strong>
              <small>
                {memberEvents.length > 0
                  ? `共 ${memberEvents.length} 条记录`
                  : member.status === "working"
                    ? "正在检索中…"
                    : "当前会话暂无记录"}
              </small>
            </div>
          </div>
          <button
            type="button"
            className="member-dialog-mention-btn"
            onClick={() => {
              onMention(member.mention);
              onClose();
            }}
          >
            <AtSign size={13} aria-hidden="true" />
            <span>{member.mention} 追问</span>
          </button>
        </div>

        {memberEvents.length === 0 ? (
          <div className="member-dialog-empty">
            <p>{member.name} 本次会话暂未发送消息。</p>
            <small>{member.summary}</small>
            <button
              type="button"
              className="member-dialog-mention-btn"
              onClick={() => {
                onMention(member.mention);
                onClose();
              }}
            >
              <AtSign size={13} aria-hidden="true" />
              <span>立即 {member.mention} 发起查询</span>
            </button>
          </div>
        ) : (
          <div className="member-dialog-list">
            {[...memberEvents].reverse().map((ev) => {
              if (ev.kind === "tool_result" && ev.toolCard) {
                return (
                  <article className="member-dialog-card" key={ev.id}>
                    <div className="member-dialog-card-meta">
                      <span>{ev.timestamp || "刚刚"}</span>
                      {ev.latencyMs ? <span>{ev.latencyMs}ms</span> : null}
                    </div>
                    <ToolCardBody
                      card={ev.toolCard}
                      event={ev}
                      validation={latestValidation}
                      itinerary={itinerary}
                      runId={runId ?? undefined}
                      itineraryRunId={itineraryRunId ?? undefined}
                      isOffline={isOffline}
                      onReply={(card, item) => emitReply(card, item, ev)}
                      onAdopt={emitAdopt ? (card, item) => emitAdopt(card, item, ev) : undefined}
                      onAdoptMany={emitAdoptMany ? (card, chosen) => emitAdoptMany(card, chosen, ev) : undefined}
                      pendingAdoptKeys={pendingAdoptKeys}
                      isFirstRunRunning={isFirstRunRunning}
                      wishlistNames={wishlistNames}
                      onAddToWishlist={onAddToWishlist}
                    />
                  </article>
                );
              }
              if (ev.kind === "agent_progress" || (ev.kind === "tool_result" && !ev.toolCard)) {
                const retryTarget: "点点" | "小红书" =
                  (ev.targetPersona === "小红书" || member.name === "小红书") ? "小红书" : "点点";
                return (
                  <article className="member-dialog-card is-warn" key={ev.id}>
                    <div className="member-dialog-card-meta">
                      <span>后台补充异常</span>
                      <span>{ev.timestamp}</span>
                    </div>
                    <p>{ev.detail || ev.label || "后台查询暂未返回结果"}</p>
                    {onRetryEnrichment && (
                      <button
                        type="button"
                        className="member-dialog-mention-btn"
                        onClick={() => {
                          onRetryEnrichment(retryTarget, ev.runId);
                          onClose();
                        }}
                      >
                        <RotateCcw size={13} aria-hidden="true" />
                        <span>重试{retryTarget}</span>
                      </button>
                    )}
                  </article>
                );
              }
              if (ev.kind === "itinerary_diff" && ev.diff) {
                return (
                  <article className="member-dialog-card" key={ev.id}>
                    <div className="member-dialog-card-meta">
                      <strong>{ev.diff.headline}</strong>
                      <span>{ev.timestamp}</span>
                    </div>
                    {ev.diff.items.length > 0 && (
                      <ul className="member-dialog-diff-list">
                        {ev.diff.items.map((item, idx) => (
                          <li key={`${item.section}-${idx}`}>{item.detail}</li>
                        ))}
                      </ul>
                    )}
                  </article>
                );
              }
              return (
                <article className="member-dialog-card" key={ev.id}>
                  <div className="member-dialog-card-meta">
                    <strong>{ev.label || "校验结果"}</strong>
                    <span>{ev.timestamp}</span>
                  </div>
                  {ev.detail && <p>{ev.detail}</p>}
                </article>
              );
            })}
          </div>
        )}
      </div>
    </WorkbenchDialog>
  );
}
