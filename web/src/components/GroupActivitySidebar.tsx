import {
  Activity,
  AtSign,
  Bookmark,
  Compass,
  Loader2,
  Maximize2,
  PanelRightClose,
} from "lucide-react";
import type { BackgroundEnrichmentState, GuideHighlight, Itinerary, TraceEvent } from "../types";
import type { InspectorTab } from "./TripDetails";
import { EventTimeline, formatElapsed } from "./ConversationParts";
import { BotAvatar } from "./GroupChatFeed";
import { LiveItineraryContent } from "./LiveItineraryDock";
import { WishlistPanel } from "./WishlistPanel";
import {
  deriveActiveWorker,
  deriveBotRoster,
  pendingSectionLabel,
} from "../lib/groupChat";
import { isFailedRunStatus } from "../lib/failedDraft";
import type { BotRosterEntry } from "../lib/groupChat";
import { toolSpeakerPersona } from "../lib/toolLabel";
import { getActiveDrag } from "../lib/workspace";
import type { WishlistItem } from "../lib/workspace";
import type { AddWishlistInput } from "../features/workbench/useWishlist";
import { AnimatedProgress, ContextMenu, SegmentedControl, SpotlightCard } from "./motion";

const TIMELINE_EVENT_KINDS = new Set([
  "run_start",
  "plan_created",
  "tool_result",
  "guard_trigger",
  "replan",
  "llm_attempt",
  "model_fallback",
  "output_validated",
  "run_end",
]);

export function GroupActivitySidebar({
  activeTab,
  onSelectTab,
  itinerary,
  events,
  runProgress,
  streamingThinking,
  streamingAnswer,
  elapsedMs,
  isSending,
  pendingSections,
  backgroundEnrichment,
  runId,
  runStatus,
  guideHighlights,
  wishlist = [],
  wishlistNames,
  onAddWishlistItem,
  onRemoveWishlistItem,
  onRemoveWishlistItems,
  readOnly = false,
  onMention,
  onOpenInspector,
  onLocateEvidence,
  onAdoptHighlight,
  pendingAdoptKeys,
  onQuickEdit,
  onReplanFromNow,
  onInspectMember,
  onHide,
}: {
  activeTab: "activity" | "itinerary" | "wishlist";
  onSelectTab: (tab: "activity" | "itinerary" | "wishlist") => void;
  itinerary: Itinerary | null;
  events: TraceEvent[];
  runProgress: TraceEvent | null;
  streamingThinking: string;
  streamingAnswer: string;
  elapsedMs: number;
  isSending: boolean;
  pendingSections: string[];
  backgroundEnrichment?: BackgroundEnrichmentState | null;
  runId?: string | null;
  runStatus?: string;
  guideHighlights?: GuideHighlight[];
  wishlist?: WishlistItem[];
  wishlistNames?: Set<string>;
  onAddWishlistItem?: (input: AddWishlistInput) => boolean;
  onRemoveWishlistItem?: (id: string) => void;
  onRemoveWishlistItems?: (ids: string[]) => void;
  readOnly?: boolean;
  onMention: (mention: string) => void;
  onOpenInspector: (tab?: InspectorTab, options?: { portable?: boolean; mapEntryId?: string | null }) => void;
  onLocateEvidence?: (target: { callId?: string; persona?: string }) => void;
  onAdoptHighlight?: (highlight: GuideHighlight) => void;
  pendingAdoptKeys?: ReadonlySet<string>;
  onQuickEdit?: (prompt: string) => void;
  onReplanFromNow?: (input: { dayIndex: number; currentTime?: string; skipTitles?: string[]; reason?: string }) => void;
  onInspectMember?: (member: BotRosterEntry) => void;
  onHide: () => void;
}) {
  const pendingLabels = pendingSections.map(pendingSectionLabel);
  const bgRunning = !isSending && backgroundEnrichment?.status === "running";
  const activeWorker = deriveActiveWorker({
    events,
    runProgress,
    streamingThinking,
    streamingAnswer,
    isSending,
    elapsedMs,
    backgroundEnrichment,
  });
  const roster = deriveBotRoster(events, activeWorker, isSending, backgroundEnrichment);
  const sessionPersonas = new Set<string>();
  for (const event of events) {
    if (event.kind === "tool_result" && event.toolCard) {
      sessionPersonas.add(event.toolCard.persona || toolSpeakerPersona(event.tool).name);
    } else if (event.kind === "tool_call" && !event.tool?.startsWith("local__")) {
      sessionPersonas.add("本地模型");
    } else if (event.kind === "itinerary_diff") {
      sessionPersonas.add("校验器");
    }
  }
  const hasTimeline = events.some((event) => TIMELINE_EVENT_KINDS.has(event.kind));

  return (
    <aside
      className="live-itinerary-dock group-activity-sidebar"
      aria-label="当前行程实时看板"
    >
      <header className="dock-header sidebar-switch-header">
        <SegmentedControl
          className="sidebar-mode-tabs"
          ariaLabel="右侧协作视图"
          value={activeTab}
          onChange={onSelectTab}
          options={[
            {
              id: "activity",
              label: <span>谁在工作</span>,
              badge: (
                <>
                  {bgRunning && <span className="tab-bg-pill">补充中</span>}
                  {(isSending || bgRunning) && activeWorker && (
                    <i className="live-pulse-dot" aria-hidden="true" />
                  )}
                </>
              ),
            },
            {
              id: "itinerary",
              label: <span>当前行程</span>,
              onDragEnter: () => {
                if (getActiveDrag()?.kind === "wishlist-item") {
                  onSelectTab("itinerary");
                }
              },
              badge:
                isSending && pendingSections.length > 0 ? (
                  <span className="tab-pending-pill">重查中</span>
                ) : itinerary && isFailedRunStatus(runStatus) ? (
                  <span className="tab-failed-pill">未通过</span>
                ) : itinerary ? (
                  <span className="tab-ready-pill">{itinerary.destination}</span>
                ) : null,
            },
            {
              id: "wishlist",
              label: (
                <>
                  <Bookmark size={12} aria-hidden="true" />
                  <span>候选池</span>
                </>
              ),
              badge: wishlist.length > 0 ? <span className="tab-count-pill">{wishlist.length}</span> : null,
            },
          ]}
        />
        <div className="dock-header-actions">
          <button
            type="button"
            className="dock-icon-btn"
            onClick={() => onOpenInspector(isFailedRunStatus(runStatus) ? "sources" : "overview")}
            title="展开完整行程工作区"
            aria-label="展开完整行程工作区"
          >
            <Maximize2 size={14} />
          </button>
          <button
            type="button"
            className="dock-icon-btn"
            onClick={onHide}
            title="收起侧边栏"
            aria-label="收起侧边栏"
          >
            <PanelRightClose size={14} />
          </button>
        </div>
      </header>

      {isSending && pendingLabels.length > 0 && (
        <div className="dock-updating-banner" role="status">
          <Loader2 size={14} className="is-spinning" />
          <span>重新查询中：{pendingLabels.join("、")}</span>
        </div>
      )}

      {activeTab === "activity" ? (
        <div className="dock-body sidebar-activity-body">
          <section className="active-worker-spotlight" aria-label="当前正在工作">
            {(isSending || bgRunning) && activeWorker ? (
              <SpotlightCard className="worker-spotlight-card is-working">
                <div className="spotlight-head">
                  <BotAvatar persona={activeWorker.persona} tone={activeWorker.tone} />
                  <div className="spotlight-identity">
                    <div className="spotlight-title-row">
                      <strong>{activeWorker.persona}</strong>
                      <span className="spotlight-status-tag">
                        {activeWorker.isBackground ? "后台补充" : "工作中"}
                      </span>
                    </div>
                    <small>{activeWorker.role}</small>
                  </div>
                  <time className="spotlight-elapsed">{formatElapsed(activeWorker.elapsedMs)}</time>
                </div>
                <p className="spotlight-task">
                  <Activity size={13} aria-hidden="true" />
                  <span>{activeWorker.task}</span>
                </p>
                <AnimatedProgress
                  className="worker-spotlight-progress"
                  ariaLabel="助手协同进度"
                  percent={Math.min(
                    95,
                    Math.max(
                      18,
                      Math.round(
                        ((roster.filter((r) => r.status === "done").length + 0.6) /
                          Math.max(1, roster.length)) *
                          100,
                      ),
                    ),
                  )}
                />
                {activeWorker.preview && (
                  <p className="spotlight-thinking-preview">{activeWorker.preview}</p>
                )}
                {itinerary && activeWorker.isBackground && (
                  <button
                    type="button"
                    className="spotlight-jump-itinerary"
                    onClick={() => onSelectTab("itinerary")}
                  >
                    查看当前行程（{itinerary.destination}）
                  </button>
                )}
              </SpotlightCard>
            ) : (
              <SpotlightCard className="worker-spotlight-card is-idle">
                <div className="spotlight-idle-row">
                  <Compass size={15} aria-hidden="true" />
                  <div>
                    <strong>全员待命</strong>
                    <p>可在左侧回复任意消息，或点击成员旁的 @ 直接交办。</p>
                  </div>
                </div>
                {itinerary && (
                  <button
                    type="button"
                    className="spotlight-jump-itinerary"
                    onClick={() => onSelectTab("itinerary")}
                  >
                    查看当前行程（{itinerary.destination}）
                  </button>
                )}
              </SpotlightCard>
            )}
          </section>

          <section className="bot-roster-section" aria-label="群成员状态">
            <div className="bot-roster-head">
              <h3>群成员状态</h3>
              <span>{roster.length} 位协作者</span>
            </div>
            <ul className="bot-roster-list">
              {roster.map((entry) => {
                const isLocalModel = entry.id === "model" || entry.name === "本地模型";
                const canLocate = Boolean(onLocateEvidence && (entry.callsCount > 0 || sessionPersonas.has(entry.name)));
                const canInspect = !isLocalModel && Boolean(onInspectMember);
                const clickable = isLocalModel ? canLocate : canInspect || canLocate;
                return (
                <li key={entry.id} className={`bot-roster-row status-${entry.status}`}>
                  <ContextMenu
                    className="bot-roster-context-inner"
                    ariaLabel={`${entry.name} 快捷操作`}
                    actions={[
                      ...(!isLocalModel && onInspectMember
                        ? [
                            {
                              id: "inspect-member",
                              label: `查看 ${entry.name} 发送的信息`,
                              onSelect: () => onInspectMember(entry),
                            },
                          ]
                        : []),
                      {
                        id: "locate-member",
                        label: `定位 ${entry.name} 最新发言`,
                        disabled: !canLocate,
                        onSelect: () => onLocateEvidence?.({ persona: entry.name }),
                      },
                      {
                        id: "mention-member",
                        label: `在输入框 @${entry.name}`,
                        onSelect: () => onMention(entry.mention),
                      },
                      {
                        id: "jump-itinerary-tab",
                        label: "切换到当前行程",
                        dividerBefore: true,
                        onSelect: () => onSelectTab("itinerary"),
                      },
                    ]}
                  >
                    <button
                      type="button"
                      className="roster-identity-btn"
                      onClick={() => {
                        if (canInspect && onInspectMember) {
                          onInspectMember(entry);
                          return;
                        }
                        if (canLocate) {
                          onLocateEvidence?.({ persona: entry.name });
                        }
                      }}
                      disabled={!clickable}
                      title={
                        canInspect
                          ? `弹窗查看 ${entry.name} 发送的信息`
                          : canLocate
                            ? `在左侧群聊定位 ${entry.name} 的最新发言`
                            : `${entry.name} 暂无发言`
                      }
                    >
                      <span className={`roster-status-dot status-${entry.status}`} aria-hidden="true" />
                      <BotAvatar persona={entry.name} tone={entry.tone} />
                      <div className="bot-roster-copy">
                        <div className="bot-roster-top">
                          <strong>{entry.name}</strong>
                          <span className="bot-roster-meta">
                            {entry.status === "working"
                              ? `工作中 · ${formatElapsed(entry.totalLatencyMs)}`
                              : entry.status === "done"
                                ? `已回 ${entry.callsCount} 条${entry.totalLatencyMs ? ` · ${(entry.totalLatencyMs / 1000).toFixed(1)}s` : ""}`
                                : entry.status === "skipped"
                                  ? "超时已跳过"
                                  : entry.status === "error"
                                    ? "本次异常"
                                    : "待命"}
                          </span>
                        </div>
                        <small title={entry.summary}>
                          {entry.status === "working" ? `进行中：${entry.summary}` : entry.summary}
                        </small>
                      </div>
                    </button>
                    <button
                      type="button"
                      className="roster-mention-btn"
                      onClick={() => onMention(entry.mention)}
                      title={`@ ${entry.name}`}
                      aria-label={`在输入框提及 ${entry.name}`}
                    >
                      <AtSign size={13} />
                    </button>
                  </ContextMenu>
                </li>
                );
              })}
            </ul>
          </section>
        </div>
      ) : activeTab === "wishlist" ? (
        <WishlistPanel
          wishlist={wishlist}
          itinerary={itinerary}
          isUpdating={isSending}
          readOnly={readOnly || !onAddWishlistItem}
          onAddWishlistItem={onAddWishlistItem ?? (() => false)}
          onRemoveWishlistItem={onRemoveWishlistItem ?? (() => {})}
          onRemoveWishlistItems={onRemoveWishlistItems}
          onQuickEdit={readOnly ? undefined : onQuickEdit}
        />
      ) : (
        <LiveItineraryContent
          itinerary={itinerary}
          isUpdating={isSending}
          pendingSections={pendingSections}
          runId={runId}
          runStatus={runStatus}
          guideHighlights={guideHighlights}
          wishlistNames={wishlistNames}
          onAddToWishlist={onAddWishlistItem}
          onOpenInspector={onOpenInspector}
          onLocateEvidence={onLocateEvidence}
          onAdoptHighlight={onAdoptHighlight}
          pendingAdoptKeys={pendingAdoptKeys}
          onQuickEdit={onQuickEdit}
          onReplanFromNow={onReplanFromNow}
        />
      )}

      {hasTimeline && (
        <div className="sidebar-timeline-footer">
          <EventTimeline events={events} />
        </div>
      )}
    </aside>
  );
}
