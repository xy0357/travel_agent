import { useEffect, useRef, useState } from "react";
import {
  BookmarkCheck,
  BookmarkPlus,
  Check,
  ChevronDown,
  ChevronRight,
  CornerUpLeft,
  ExternalLink,
  MapPin,
  RotateCcw,
  ShieldCheck,
  TrainFront,
  UserCheck,
  Wrench,
} from "lucide-react";
import { GroupMemberAvatar } from "./GroupAvatars";
import { ContextMenu, MagneticButton, SpotlightCard } from "./motion";
import { pushToast } from "../lib/motionPrimitives";
import { api, safeHttpUrl } from "../lib/api";
import { isFailedRunStatus, sanitizeFailedAssistantAnswer } from "../lib/failedDraft";
import type {
  ChatLocateTarget,
  ChatMessage,
  Itinerary,
  ReplyReference,
  RouteProximityBadge,
  ToolCard,
  ToolCardItem,
  TraceEvent,
} from "../types";
import { inferWishlistCategory } from "../lib/workspace";
import type { AddWishlistInput } from "../features/workbench/useWishlist";
import { displayTravelRequest } from "../lib/origin";
import { formatElapsed, MarkdownAnswer } from "./ConversationParts";
import { formatCurrency } from "../lib/format";
import { toolSpeakerPersona } from "../lib/toolLabel";
import type { ToolSpeakerPersona } from "../lib/toolLabel";
import {
  adoptPromptForCard,
  adoptPromptForCardItems,
  buildRoundFeed,
  computeClientCardProximity,
  deriveActiveWorker,
  describeCardItem,
  formatBatchReplyQuote,
  formatReplyQuote,
  groupIntoRounds,
  parseMentionTokens,
  resolveToolProvenance,
  selectLeadToolResult,
} from "../lib/groupChat";
import { buildAdoptKey } from "../lib/steerQueue";

function MentionText({ text }: { text: string }) {
  return (
    <>
      {parseMentionTokens(text).map((segment, index) =>
        segment.mention ? (
          <span className="mention-pill" key={`${segment.text}-${index}`}>
            {segment.text}
          </span>
        ) : (
          <span key={`${index}-${segment.text.slice(0, 8)}`}>{segment.text}</span>
        ),
      )}
    </>
  );
}

export function BotAvatar({
  persona,
  tone,
}: {
  persona: string;
  tone: ToolSpeakerPersona["badgeTone"];
}) {
  return <GroupMemberAvatar persona={persona} className={`group-bot-avatar tone-${tone}`} />;
}

function ReasoningTraceBlock({
  roundKey,
  isLatest,
  reasoningEvents,
  streamingThinking,
  isSending,
}: {
  roundKey: string;
  isLatest: boolean;
  reasoningEvents: TraceEvent[];
  streamingThinking: string;
  isSending: boolean;
}) {
  const [userExpanded, setUserExpanded] = useState<boolean | null>(null);
  const hasStream = isLatest && isSending && Boolean(streamingThinking.trim());
  const defaultOpen = isLatest;
  const open = userExpanded ?? defaultOpen;
  if (!reasoningEvents.length && !hasStream) return null;

  return (
    <div className="group-msg-row">
      <BotAvatar persona="本地模型" tone="purple" />
      <section
        className={`group-msg-bubble trace-reasoning ${open ? "is-open" : "is-collapsed"}`}
        aria-label="本地模型推理过程"
        data-round={roundKey}
      >
        <button
          type="button"
          className="trace-reasoning-toggle"
          aria-expanded={open}
          onClick={() => setUserExpanded((current) => !(current ?? defaultOpen))}
        >
          {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
          <span className="persona-badge tone-purple">本地模型</span>
          <strong>推理轨迹</strong>
          <small>
            {hasStream
              ? "实时推理中…"
              : isLatest
                ? `${reasoningEvents.length} 步思考`
                : `历史推理 · ${reasoningEvents.length} 步（点击展开）`}
          </small>
        </button>
        <div className={`expandable-card-body ${open ? "is-open" : ""}`} aria-hidden={!open}>
          <div className="expandable-card-inner">
            <ol className="trace-reasoning-steps">
              {reasoningEvents.map((event) => (
                <li key={event.id} className="trace-reasoning-step">
                  <span className="trace-rail-dot" aria-hidden="true" />
                  <div className="trace-step-body">
                    <div className="trace-step-meta">
                      <span>{event.thinkingSource === "model" ? "模型思考" : "调度意图"}</span>
                      {event.step !== undefined && <span>第 {event.step} 步</span>}
                      {event.latencyMs ? <span>{(event.latencyMs / 1000).toFixed(1)}s</span> : null}
                    </div>
                    <p>
                      <MentionText text={event.text ?? event.detail ?? event.label} />
                    </p>
                  </div>
                </li>
              ))}
              {hasStream && (
                <li className="trace-reasoning-step is-streaming">
                  <span className="trace-rail-dot" aria-hidden="true" />
                  <div className="trace-step-body">
                    <div className="trace-step-meta">
                      <span>本地模型 · 实时思考</span>
                    </div>
                    <p>{streamingThinking}</p>
                  </div>
                </li>
              )}
            </ol>
          </div>
        </div>
      </section>
    </div>
  );
}

export function ToolCardBody({
  card,
  event,
  validation,
  itinerary,
  runId,
  itineraryRunId,
  isOffline = false,
  readOnly = false,
  onReply,
  onAdopt,
  onAdoptMany,
  pendingAdoptKeys,
  isFirstRunRunning = false,
  wishlistNames,
  onAddToWishlist,
}: {
  card: ToolCard;
  event: TraceEvent;
  validation?: TraceEvent;
  itinerary?: Itinerary | null;
  runId?: string;
  itineraryRunId?: string;
  isOffline?: boolean;
  readOnly?: boolean;
  onReply: (card: ToolCard, item?: ToolCardItem, ev?: TraceEvent) => void;
  onAdopt?: (card: ToolCard, item?: ToolCardItem, ev?: TraceEvent) => void;
  onAdoptMany?: (card: ToolCard, items: ToolCardItem[], ev?: TraceEvent) => void;
  pendingAdoptKeys?: ReadonlySet<string>;
  isFirstRunRunning?: boolean;
  wishlistNames?: Set<string>;
  onAddToWishlist?: (input: AddWishlistInput) => void;
}) {
  const isItemAdoptPending = (item?: ToolCardItem) => {
    if (!pendingAdoptKeys || pendingAdoptKeys.size === 0) return false;
    const key = buildAdoptKey(
      formatReplyQuote(card, item, { callId: event.callId, tool: event.tool }),
      adoptPromptForCard(card, item),
    );
    return pendingAdoptKeys.has(key);
  };
  const firstRunAdoptTitle = isFirstRunRunning
    ? "首次规划生成中，点击将在短暂防抖后合并接管并复用已查资料"
    : undefined;
  const [expanded, setExpanded] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [expandedDetails, setExpandedDetails] = useState<Record<string, boolean>>({});
  const [resolvedProximities, setResolvedProximities] = useState<Record<string, RouteProximityBadge>>({});
  const proximityFetchKeyRef = useRef("");
  const provenance = resolveToolProvenance(event, validation);
  const items = card.items ?? [];
  const multiSelectable = Boolean(
    onAdoptMany && ["rednote", "diandian", "place", "guide", "hotel"].includes(card.cardType) && items.length > 0,
  );
  const selectedItems = multiSelectable ? items.filter((item) => selectedIds.includes(item.id)) : [];
  const toggleSelected = (itemId: string) => {
    setSelectedIds((current) =>
      current.includes(itemId) ? current.filter((id) => id !== itemId) : [...current, itemId],
    );
  };
  const toggleDetail = (itemId: string) => {
    setExpandedDetails((current) => ({ ...current, [itemId]: !current[itemId] }));
  };
  const allSelected = multiSelectable && items.length > 0 && selectedItems.length === items.length;
  const primaryRailItem: ToolCardItem | undefined =
    card.cardType === "rail"
      ? items.find((item) => provenance.adoptedTrainCodes.includes(item.trainCode ?? item.title)) ?? items[0]
      : undefined;

  useEffect(() => {
    setResolvedProximities({});
    proximityFetchKeyRef.current = "";
  }, [itineraryRunId, itinerary]);

  useEffect(() => {
    const proximityRunId = !isOffline && !readOnly ? itineraryRunId : undefined;
    if (!proximityRunId || !itinerary) return;
    if (card.cardType !== "rednote" && card.cardType !== "diandian" && card.cardType !== "guide" && card.cardType !== "hotel") return;
    const hasGeoAnchors =
      (itinerary.mapPlaces?.length ?? 0) > 0 ||
      itinerary.days.some((d) => d.items.some((it) => Boolean(it.geo)));
    if (!hasGeoAnchors) return;
    const unresolved = items
      .filter((item) => !computeClientCardProximity(item, itinerary) && !resolvedProximities[item.id])
      .slice(0, 8)
      .map((item) => ({
        id: item.id,
        title: item.title,
        ...(item.subtitle ? { subtitle: item.subtitle } : {}),
        ...(item.detail ? { detail: item.detail } : {}),
      }));
    if (unresolved.length === 0) return;
    const fetchKey = `${proximityRunId}:${event.id}:${unresolved.map((u) => u.id).join(",")}`;
    if (proximityFetchKeyRef.current === fetchKey) return;
    proximityFetchKeyRef.current = fetchKey;
    let cancelled = false;
    void api
      .resolveCardProximity(proximityRunId, unresolved)
      .then((res) => {
        if (!cancelled && res.proximities && Object.keys(res.proximities).length > 0) {
          setResolvedProximities((prev) => ({ ...prev, ...res.proximities }));
        }
      })
      .catch(() => {
        // Proximity hint is strictly progressive enhancement.
      });
    return () => {
      cancelled = true;
    };
  }, [runId, itineraryRunId, isOffline, readOnly, event.id, card.cardType, itinerary, items.length]);

  return (
    <div className="tool-entry-block" data-call-id={event.callId || undefined}>
      {card.cardType === "mediation" && card.mediation ? (
        <div className="mediation-card-panel">
          <div className="tool-headline-row">
            <p className="tool-card-headline">{card.mediation.headline}</p>
            <div className="tool-item-actions">
              {onAdopt && (() => {
                const pending = isItemAdoptPending(undefined);
                return (
                  <button
                    type="button"
                    className="adopt-row-button"
                    disabled={pending}
                    title={firstRunAdoptTitle}
                    onClick={() => onAdopt(card, undefined, event)}
                  >
                    <Check size={13} />
                    <span>{pending ? "待接管…" : "按此折中排期"}</span>
                  </button>
                );
              })()}
              {card.replyable !== false && (
                <button
                  type="button"
                  className="reply-trigger-button"
                  onClick={() => onReply(card, undefined, event)}
                >
                  <CornerUpLeft size={13} />
                  <span>回复</span>
                </button>
              )}
            </div>
          </div>
          {card.mediation.members.length > 0 && (
            <div className="mediation-members-row">
              {card.mediation.members.map((member) => (
                <span key={member.role} className="mediation-member-chip" title={member.summary}>
                  <strong>{member.role}</strong>
                  <span>{member.summary}</span>
                </span>
              ))}
            </div>
          )}
          {card.mediation.conflicts.length > 0 && (
            <div className="mediation-conflicts">
              {card.mediation.conflicts.map((conflict, idx) => (
                <p key={idx}>{conflict}</p>
              ))}
            </div>
          )}
          <div className="mediation-blocks-grid">
            {card.mediation.sharedBlocks.map((blk, idx) => (
              <div key={`shared-${idx}`} className="mediation-block is-shared">
                <div className="mediation-block-head">
                  <span className="mediation-kind-tag is-shared">全员同行段</span>
                  <strong>{blk.slot} · {blk.title.replace(/^全员同行段\s*·\s*/, "")}</strong>
                </div>
                <p>{blk.detail}</p>
              </div>
            ))}
            {card.mediation.splitBlocks.map((blk, idx) => (
              <div key={`split-${idx}`} className="mediation-block is-split">
                <div className="mediation-block-head">
                  <span className="mediation-kind-tag is-split">分头活动段</span>
                  <strong>{blk.slot} · {blk.title.replace(/^分头活动段\s*·\s*/, "")}</strong>
                </div>
                <ul className="mediation-split-groups">
                  {blk.groups.map((grp, gIdx) => (
                    <li key={gIdx}>
                      <strong>{grp.members}：</strong>
                      <span>{grp.plan}</span>
                    </li>
                  ))}
                </ul>
                {blk.rejoinNote && <small className="mediation-rejoin">汇合：{blk.rejoinNote}</small>}
              </div>
            ))}
          </div>
        </div>
      ) : card.cardType === "rail" && primaryRailItem ? (
        <div className="tool-rail-lead">
          <div className="tool-rail-row">
            <div className="tool-rail-info">
              <strong className="train-code">
                <TrainFront size={14} />
                {primaryRailItem.title}
              </strong>
              <span>{primaryRailItem.subtitle}</span>
              {primaryRailItem.meta && <small>{primaryRailItem.meta}</small>}
            </div>
            <div className="tool-rail-actions">
              {primaryRailItem.price && <strong className="inline-price">{primaryRailItem.price}</strong>}
              {provenance.adoptedTrainCodes.includes(primaryRailItem.trainCode ?? primaryRailItem.title) && (
                <span className="adopted-chip">模型选用</span>
              )}
              {onAdopt && !provenance.adoptedTrainCodes.includes(primaryRailItem.trainCode ?? primaryRailItem.title) && (() => {
                const pending = isItemAdoptPending(primaryRailItem);
                return (
                  <button
                    type="button"
                    className="adopt-row-button"
                    disabled={pending}
                    title={firstRunAdoptTitle}
                    onClick={() => onAdopt(card, primaryRailItem, event)}
                  >
                    <Check size={13} />
                    <span>{pending ? "待接管…" : "采用到行程"}</span>
                  </button>
                );
              })()}
              {card.replyable !== false && (
                <button
                  type="button"
                  className="reply-trigger-button"
                  onClick={() => onReply(card, primaryRailItem, event)}
                >
                  <CornerUpLeft size={13} />
                  <span>回复这条车次</span>
                </button>
              )}
            </div>
          </div>
          {items.length > 1 && (
            <div className="tool-candidates-drawer">
              <button
                type="button"
                className="candidates-toggle"
                aria-expanded={expanded}
                onClick={() => setExpanded((value) => !value)}
              >
                {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span>
                  {expanded
                    ? "收起候选车次"
                    : `展开全部 ${card.totalCount ?? items.length} 趟候选车次`}
                </span>
              </button>
              {expanded && (
                <ul className="candidate-list">
                  {items.map((item) => {
                    const isAdopted = provenance.adoptedTrainCodes.includes(item.trainCode ?? item.title);
                    return (
                      <li key={item.id} className={isAdopted ? "is-adopted" : ""}>
                        <div className="candidate-copy">
                          <strong>{item.title}</strong>
                          <span>{item.subtitle}</span>
                          {item.meta && <small>{item.meta}</small>}
                        </div>
                        <div className="candidate-right">
                          {item.price && <strong className="inline-price">{item.price}</strong>}
                          {isAdopted && <span className="adopted-chip">已采用</span>}
                          {onAdopt && !isAdopted && (() => {
                            const pending = isItemAdoptPending(item);
                            return (
                              <button
                                type="button"
                                className="adopt-row-button"
                                disabled={pending}
                                title={firstRunAdoptTitle}
                                onClick={() => onAdopt(card, item, event)}
                              >
                                <Check size={12} />
                                <span>{pending ? "待接管…" : "改用此项"}</span>
                              </button>
                            );
                          })()}
                          <button
                            type="button"
                            className="reply-row-button"
                            onClick={() => onReply(card, item, event)}
                          >
                            <CornerUpLeft size={12} />
                            回复
                          </button>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          )}
        </div>
      ) : (
        <div className="tool-generic-body">
          <div className="tool-headline-row">
            <p className="tool-card-headline">{card.headline}</p>
            <div className="tool-item-actions">
              {multiSelectable && items.length > 1 && (
                <button
                  type="button"
                  className="select-all-button"
                  onClick={() => setSelectedIds(allSelected ? [] : items.map((item) => item.id))}
                >
                  {allSelected ? "取消全选" : `全选 (${items.length})`}
                </button>
              )}
              {onAdopt && ["rednote", "diandian", "place", "guide", "flight", "hotel", "route"].includes(card.cardType) && (() => {
                const pending = isItemAdoptPending(items[0]);
                return (
                  <button
                    type="button"
                    className="adopt-row-button"
                    disabled={pending}
                    title={firstRunAdoptTitle}
                    onClick={() => onAdopt(card, items[0], event)}
                  >
                    <Check size={13} />
                    <span>{pending ? "待接管…" : "采用到行程"}</span>
                  </button>
                );
              })()}
              {card.replyable !== false && (
                <button
                  type="button"
                  className="reply-trigger-button"
                  onClick={() => onReply(card, undefined, event)}
                >
                  <CornerUpLeft size={13} />
                  <span>回复</span>
                </button>
              )}
            </div>
          </div>
          {items.length > 0 && (
            <ul className="tool-card-items">
              {items.slice(0, expanded ? items.length : 4).map((item) => {
                const isSelected = selectedIds.includes(item.id);
                const detailText = item.detail?.trim() || "";
                const hasExtraDetail = Boolean(
                  detailText && detailText !== (item.subtitle || "").trim(),
                );
                const isDetailOpen = Boolean(expandedDetails[item.id]);
                const prox =
                  ["rednote", "diandian", "place", "guide", "hotel"].includes(card.cardType)
                    ? computeClientCardProximity(item, itinerary) ?? resolvedProximities[item.id]
                    : undefined;
                return (
                  <li key={item.id} className={`tool-card-item ${isSelected ? "is-selected" : ""}`.trim()}>
                    {multiSelectable && (
                      <input
                        type="checkbox"
                        className="tool-item-checkbox"
                        checked={isSelected}
                        aria-label={`选择 ${item.title}`}
                        onChange={() => toggleSelected(item.id)}
                      />
                    )}
                    <div className="tool-item-copy">
                      <div className="tool-item-title-row">
                        <strong>
                          {card.cardType === "rednote" ? `笔记标题：“${item.title}”` : item.title}
                        </strong>
                        {prox && (
                          <span className={`proximity-badge is-${prox.tier}`} title={prox.label}>
                            {prox.label}
                          </span>
                        )}
                      </div>
                      {item.subtitle && <span>{item.subtitle}</span>}
                      {hasExtraDetail && (
                        <>
                          <button
                            type="button"
                            className="tool-detail-toggle"
                            aria-expanded={isDetailOpen}
                            onClick={() => toggleDetail(item.id)}
                          >
                            {isDetailOpen ? "收起详情" : "展开内容"}
                          </button>
                          {isDetailOpen && <p className="tool-item-detail">{detailText}</p>}
                        </>
                      )}
                      {item.meta && <small>{item.meta}</small>}
                    </div>
                    <div className="tool-item-actions">
                      {item.price && <strong className="inline-price">{item.price}</strong>}
                      {(() => {
                        const safeUrl = safeHttpUrl(item.url);
                        return safeUrl ? (
                          <a href={safeUrl} target="_blank" rel="noopener noreferrer" aria-label={`打开${item.title}`}>
                            <ExternalLink size={12} />
                          </a>
                        ) : null;
                      })()}
                      {onAdopt && ["rednote", "diandian", "place", "guide", "flight", "hotel", "route"].includes(card.cardType) && (() => {
                        const pending = isItemAdoptPending(item);
                        return (
                          <button
                            type="button"
                            className="adopt-row-button"
                            disabled={pending}
                            title={firstRunAdoptTitle}
                            onClick={() => onAdopt(card, item, event)}
                          >
                            <Check size={12} />
                            <span>{pending ? "待接管…" : "改用此项"}</span>
                          </button>
                        );
                      })()}
                      {onAddToWishlist && ["rednote", "diandian", "place", "guide", "hotel"].includes(card.cardType) && item.title.trim() && (() => {
                        const saved = wishlistNames?.has(item.title.trim().toLowerCase());
                        return (
                          <button
                            type="button"
                            className={`wishlist-row-button ${saved ? "is-saved" : ""}`}
                            onClick={() =>
                              onAddToWishlist({
                                name: item.title.trim(),
                                category: inferWishlistCategory(item.title, item.subtitle || card.headline),
                                source_persona: card.persona,
                                note: item.detail || item.subtitle || item.meta || "",
                              })
                            }
                            title={saved ? "已在候选池" : "加入景点/美食候选池"}
                          >
                            {saved ? <BookmarkCheck size={12} /> : <BookmarkPlus size={12} />}
                            <span>{saved ? "已收藏" : "收藏"}</span>
                          </button>
                        );
                      })()}
                      <button
                        type="button"
                        className="reply-row-button"
                        onClick={() => onReply(card, item, event)}
                        title={`回复：${describeCardItem(card, item)}`}
                      >
                        <CornerUpLeft size={12} />
                        回复
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
          {multiSelectable && selectedItems.length > 0 && (
            <div className="tool-batch-bar" role="region" aria-label="批量操作所选资料">
              <span>已选 {selectedItems.length} 项</span>
              <div className="tool-batch-actions">
                <button
                  type="button"
                  className="batch-adopt-btn"
                  onClick={() => {
                    onAdoptMany?.(card, selectedItems, event);
                    setSelectedIds([]);
                  }}
                >
                  <Check size={12} />
                  <span>批量采纳 ({selectedItems.length})</span>
                </button>
                {onAddToWishlist && (
                  <button
                    type="button"
                    className="batch-wishlist-btn"
                    onClick={() => {
                      selectedItems.forEach((it) =>
                        onAddToWishlist({
                          name: it.title.trim(),
                          category: inferWishlistCategory(it.title, it.subtitle || card.headline),
                          source_persona: card.persona,
                          note: it.detail || it.subtitle || it.meta || "",
                        }),
                      );
                      setSelectedIds([]);
                    }}
                  >
                    <BookmarkPlus size={12} />
                    <span>批量收藏</span>
                  </button>
                )}
                <button
                  type="button"
                  className="batch-clear-btn"
                  onClick={() => setSelectedIds([])}
                >
                  清空
                </button>
              </div>
            </div>
          )}
          {items.length > 4 && (
            <button
              type="button"
              className="candidates-toggle"
              onClick={() => setExpanded((value) => !value)}
            >
              {expanded ? "收起更多条目" : `展开全部 ${card.totalCount ?? items.length} 条`}
            </button>
          )}
        </div>
      )}

      <footer className="provenance-track" aria-label="来源核验追踪">
        <span className={provenance.returned ? "is-done" : ""}>
          <Wrench size={12} />
          1. 工具已返回
        </span>
        <span className={provenance.adopted ? "is-done" : ""}>
          <UserCheck size={12} />
          2. 模型已采用
        </span>
        <span className={provenance.validated ? "is-done" : ""}>
          <ShieldCheck size={12} />
          3. 校验已通过
        </span>
      </footer>
    </div>
  );
}

function ToolGroupCard({
  persona,
  events,
  validation,
  itinerary,
  runId,
  itineraryRunId,
  isOffline = false,
  readOnly = false,
  isLatestRound,
  locateTarget,
  onReply,
  onAdopt,
  pendingAdoptKeys,
  isFirstRunRunning = false,
  wishlistNames,
  onAddToWishlist,
}: {
  persona: ToolSpeakerPersona;
  events: TraceEvent[];
  validation?: TraceEvent;
  itinerary?: Itinerary | null;
  runId?: string;
  itineraryRunId?: string;
  isOffline?: boolean;
  readOnly?: boolean;
  isLatestRound: boolean;
  locateTarget?: ChatLocateTarget | null;
  onReply: (ref: ReplyReference) => void;
  onAdopt?: (ref: ReplyReference, prompt: string) => void;
  pendingAdoptKeys?: ReadonlySet<string>;
  isFirstRunRunning?: boolean;
  wishlistNames?: Set<string>;
  onAddToWishlist?: (input: AddWishlistInput) => void;
}) {
  const [groupExpanded, setGroupExpanded] = useState(false);
  const leadEvent = selectLeadToolResult(events, validation);
  const leadCard = leadEvent.toolCard;
  const secondaryEvents = events.filter((event) => event.id !== leadEvent.id && event.toolCard);
  useEffect(() => {
    if (locateTarget?.callId && secondaryEvents.some((ev) => ev.callId === locateTarget.callId)) {
      setGroupExpanded(true);
    }
  }, [locateTarget?.nonce]);
  if (!leadCard) return null;
  const totalLatency = events.reduce((sum, event) => sum + (event.latencyMs ?? 0), 0);

  const emitReply = (card: ToolCard, item?: ToolCardItem, ev?: TraceEvent) => {
    const sourceEvent = ev ?? leadEvent;
    onReply(
      formatReplyQuote(card, item, {
        callId: sourceEvent.callId,
        tool: sourceEvent.tool,
      }),
    );
  };

  const emitAdopt = onAdopt
    ? (card: ToolCard, item?: ToolCardItem, ev?: TraceEvent) => {
        const sourceEvent = ev ?? leadEvent;
        const ref = formatReplyQuote(card, item, {
          callId: sourceEvent.callId,
          tool: sourceEvent.tool,
        });
        onAdopt(ref, adoptPromptForCard(card, item));
      }
    : undefined;

  const emitAdoptMany = onAdopt
    ? (card: ToolCard, chosen: ToolCardItem[], ev?: TraceEvent) => {
        const sourceEvent = ev ?? leadEvent;
        const ref = formatBatchReplyQuote(card, chosen, {
          callId: sourceEvent.callId,
          tool: sourceEvent.tool,
        });
        onAdopt(ref, adoptPromptForCardItems(card, chosen));
      }
    : undefined;

  return (
    <div className="group-msg-row">
      <BotAvatar persona={persona.name} tone={persona.badgeTone} />
      <SpotlightCard className="tool-card-spotlight">
        <article
          className={`group-msg-bubble group-tool-card ${!isLatestRound ? "is-historical" : ""}`}
          aria-label={`${persona.name}返回结果`}
          data-persona={persona.name}
          data-call-ids={events.map((ev) => ev.callId).filter(Boolean).join(",")}
        >
          <div className="group-tool-header">
            <span className={`persona-badge tone-${persona.badgeTone}`}>{persona.name}</span>
            <span className="group-tool-role">{persona.role}</span>
            {!isLatestRound && <span className="history-tag">历史消息</span>}
            <span className="group-tool-time">{leadEvent.timestamp}</span>
            {totalLatency > 0 ? <span className="group-tool-latency">{totalLatency}ms</span> : null}
          </div>

          <ToolCardBody
            card={leadCard}
            event={leadEvent}
            validation={validation}
            itinerary={itinerary}
            runId={runId}
            itineraryRunId={itineraryRunId}
            isOffline={isOffline}
            readOnly={readOnly}
            onReply={emitReply}
            onAdopt={emitAdopt}
            onAdoptMany={emitAdoptMany}
            pendingAdoptKeys={pendingAdoptKeys}
            isFirstRunRunning={isFirstRunRunning}
            wishlistNames={wishlistNames}
            onAddToWishlist={onAddToWishlist}
          />

          {secondaryEvents.length > 0 && (
            <div className="merged-queries-drawer">
              <button
                type="button"
                className="merged-queries-toggle"
                aria-expanded={groupExpanded}
                onClick={() => setGroupExpanded((value) => !value)}
              >
                {groupExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span>
                  {groupExpanded
                    ? `收起其余 ${secondaryEvents.length} 次${persona.name}查询`
                    : `已合并 ${events.length} 次${persona.name}查询 · 展开其余 ${secondaryEvents.length} 次`}
                </span>
              </button>
              <div
                className={`expandable-card-body ${groupExpanded ? "is-open" : ""}`}
                aria-hidden={!groupExpanded}
              >
                <div className="expandable-card-inner">
                  <div className="merged-queries-list">
                    {secondaryEvents.map((extraEvent) => (
                      <div className="merged-query-item" key={extraEvent.id}>
                        <ToolCardBody
                          card={extraEvent.toolCard!}
                          event={extraEvent}
                          validation={validation}
                          itinerary={itinerary}
                          runId={runId}
                          itineraryRunId={itineraryRunId}
                          isOffline={isOffline}
                          readOnly={readOnly}
                          onReply={emitReply}
                          onAdopt={emitAdopt}
                          onAdoptMany={emitAdoptMany}
                          pendingAdoptKeys={pendingAdoptKeys}
                          isFirstRunRunning={isFirstRunRunning}
                          wishlistNames={wishlistNames}
                          onAddToWishlist={onAddToWishlist}
                        />
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </article>
      </SpotlightCard>
    </div>
  );
}

export function GroupChatFeed({
  messages,
  events,
  itinerary,
  runId,
  itineraryRunId,
  runStatus,
  isOffline = false,
  readOnly = false,
  isSending,
  streamingThinking,
  streamingAnswer,
  runProgress,
  elapsedMs,
  locateTarget,
  onReply,
  onAdopt,
  pendingAdoptKeys,
  wishlistNames,
  onAddToWishlist,
  onRetryEnrichment,
  onLocateEvidence,
  onOpenItinerary,
  onUndoRun,
  undoRunId,
}: {
  messages: ChatMessage[];
  events: TraceEvent[];
  itinerary?: Itinerary | null;
  runId?: string;
  itineraryRunId?: string;
  runStatus?: string;
  isOffline?: boolean;
  readOnly?: boolean;
  isSending: boolean;
  streamingThinking: string;
  streamingAnswer: string;
  runProgress: TraceEvent | null;
  elapsedMs: number;
  locateTarget?: ChatLocateTarget | null;
  onReply: (ref: ReplyReference) => void;
  onAdopt?: (ref: ReplyReference, prompt: string) => void;
  pendingAdoptKeys?: ReadonlySet<string>;
  wishlistNames?: Set<string>;
  onAddToWishlist?: (input: AddWishlistInput) => void;
  onRetryEnrichment?: (persona: "点点" | "小红书", runId?: string) => void;
  onLocateEvidence?: (target: { callId?: string; persona?: string }) => void;
  onOpenItinerary: () => void;
  onUndoRun?: (runId?: string) => void;
  undoRunId?: string | null;
}) {
  const isFirstRunRunning = isSending && !itinerary;
  const feedRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!locateTarget || !feedRef.current) return undefined;
    let cancelled = false;
    let timerId: number | null = null;
    let activeEl: HTMLElement | null = null;
    const findAndHighlight = () => {
      const container = feedRef.current;
      if (!container || cancelled) return;
      let targetEl: HTMLElement | null = null;
      if (locateTarget.callId) {
        const safeId = CSS.escape(locateTarget.callId);
        const entry = container.querySelector<HTMLElement>(`[data-call-id="${safeId}"]`);
        targetEl = entry?.closest<HTMLElement>(".group-tool-card") ?? entry;
      }
      if (!targetEl && locateTarget.persona) {
        const safePersona = CSS.escape(locateTarget.persona);
        const matches = container.querySelectorAll<HTMLElement>(`[data-persona="${safePersona}"]`);
        targetEl = matches.length ? matches[matches.length - 1] : null;
      }
      if (!targetEl) return;
      activeEl = targetEl;
      targetEl.scrollIntoView({ behavior: "smooth", block: "center" });
      targetEl.classList.remove("is-locate-highlight");
      void targetEl.offsetWidth;
      targetEl.classList.add("is-locate-highlight");
      timerId = window.setTimeout(() => {
        activeEl?.classList.remove("is-locate-highlight");
      }, 2200);
    };
    const frameId = window.requestAnimationFrame(() => {
      window.requestAnimationFrame(findAndHighlight);
    });
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(frameId);
      if (timerId !== null) window.clearTimeout(timerId);
      activeEl?.classList.remove("is-locate-highlight");
    };
  }, [locateTarget?.nonce]);

  const rounds = groupIntoRounds(messages, events);
  if (!rounds.length) return null;

  const activeWorker = deriveActiveWorker({
    events,
    runProgress,
    streamingThinking,
    streamingAnswer,
    isSending,
    elapsedMs,
  });

  return (
    <div ref={feedRef} className="group-chat-feed" aria-label="多方协作群聊">
      {rounds.map((round) => {
        let lastRunEndIdx = -1;
        for (let idx = round.events.length - 1; idx >= 0; idx -= 1) {
          if (round.events[idx].kind === "run_end") {
            lastRunEndIdx = idx;
            break;
          }
        }
        const preAnswerEvents =
          lastRunEndIdx >= 0 ? round.events.slice(0, lastRunEndIdx + 1) : round.events;
        const postAnswerEvents =
          lastRunEndIdx >= 0 ? round.events.slice(lastRunEndIdx + 1) : [];
        const feedItems = buildRoundFeed(preAnswerEvents);
        const postFeedItems = postAnswerEvents.length ? buildRoundFeed(postAnswerEvents) : [];
        const validationEvent = [...round.events].reverse().find((event) => event.kind === "output_validated");
        const lastReasoningIndex = feedItems.reduce(
          (latest, item, index) => (item.kind === "reasoning" ? index : latest),
          -1,
        );
        const hasStreamingReasoning = round.isLatest && isSending && Boolean(streamingThinking.trim());

        const renderFeedItem = (
          item: ReturnType<typeof buildRoundFeed>[number],
          idx: number,
          keyPrefix: string,
        ) => {
          if (item.kind === "reasoning") {
            return (
              <ReasoningTraceBlock
                key={`${keyPrefix}-${item.key}`}
                roundKey={`${round.key}-${item.key}`}
                isLatest={round.isLatest}
                reasoningEvents={item.events}
                streamingThinking={
                  keyPrefix === "pre" && idx === lastReasoningIndex ? streamingThinking : ""
                }
                isSending={isSending}
              />
            );
          }
          if (item.kind === "handoff") {
            return (
              <div className="group-msg-row" key={`${keyPrefix}-${item.key}`}>
                <BotAvatar persona="本地模型" tone="purple" />
                <div className="group-msg-bubble group-handoff-bubble" data-persona="本地模型">
                  <div className="group-msg-head">
                    <span className="persona-badge tone-purple">本地模型</span>
                    <span className="group-tool-role">分派协作</span>
                    <span className="group-tool-time">{item.events[0].timestamp}</span>
                  </div>
                  <ul className="group-handoff-list">
                    {item.events.map((callEvent) => (
                      <li key={callEvent.id}>
                        <span className="mention-pill">
                          @{callEvent.targetPersona ?? toolSpeakerPersona(callEvent.tool).name}
                        </span>
                        <span>{callEvent.callSummary ?? "请协助查询相关信息"}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            );
          }
          if (item.kind === "agent_progress") {
            return (
              <div className="group-msg-row" key={`${keyPrefix}-${item.key}`}>
                <BotAvatar persona="调度助手" tone="amber" />
                <div className="group-msg-bubble agent-progress-card" role="status">
                  <div>
                    <strong>Agent · 进度</strong>
                    <p>{item.event.detail ?? item.event.label}</p>
                  </div>
                </div>
              </div>
            );
          }
          if (item.kind === "tool_group") {
            return (
              <ToolGroupCard
                key={`${keyPrefix}-${item.key}`}
                persona={item.persona}
                events={item.events}
                validation={validationEvent}
                itinerary={itinerary}
                runId={runId}
                itineraryRunId={itineraryRunId}
                isOffline={isOffline}
                readOnly={readOnly}
                isLatestRound={round.isLatest}
                locateTarget={locateTarget}
                onReply={onReply}
                onAdopt={onAdopt}
                pendingAdoptKeys={pendingAdoptKeys}
                isFirstRunRunning={isFirstRunRunning}
                wishlistNames={wishlistNames}
                onAddToWishlist={onAddToWishlist}
              />
            );
          }
          if (item.kind === "bg_error") {
            const personaInfo = toolSpeakerPersona(item.event.tool);
            const reason = item.event.detail || (item.event.code === "RESEARCH_TIMEOUT" ? "后台查询超时，主行程不受影响" : "后台查询暂时未返回攻略");
            return (
              <div className="group-msg-row" key={`${keyPrefix}-${item.key}`}>
                <BotAvatar persona={item.persona} tone={personaInfo.badgeTone} />
                <article
                  className="group-msg-bubble bg-enrichment-error-card"
                  data-persona={item.persona}
                  aria-label={`${item.persona}后台补充失败`}
                >
                  <div className="bg-enrichment-error-copy">
                    <div className="group-msg-head">
                      <span className={`persona-badge tone-${personaInfo.badgeTone}`}>{item.persona}</span>
                      <span className="group-tool-role">后台补充失败</span>
                    </div>
                    <p>{reason}</p>
                  </div>
                  {onRetryEnrichment && (
                    <button
                      type="button"
                      className="retry-enrichment-button"
                      data-retry-enrichment={item.persona}
                      onClick={() => onRetryEnrichment(item.persona, item.event.runId)}
                    >
                      <RotateCcw size={12} />
                      <span>重试</span>
                    </button>
                  )}
                </article>
              </div>
            );
          }
          if (item.kind === "diff") {
            const diff = item.event.diff!;
            const diffRunId = item.event.runId ?? round.runId;
            const alreadyUndone =
              /^已撤销/.test(diff.headline) ||
              round.events.some(
                (ev) => ev.kind === "itinerary_diff" && /^已撤销/.test(ev.diff?.headline ?? ""),
              );
            return (
              <div className="group-msg-row" key={`${keyPrefix}-${item.key}`}>
                <BotAvatar persona="校验器" tone="purple" />
                <SpotlightCard className="tool-card-spotlight">
                  <section className="group-msg-bubble validator-diff-card" data-persona="校验器" aria-label="校验器改动摘要">
                    <div className="validator-diff-header">
                      <span className="persona-badge tone-purple">校验器</span>
                      <strong>{diff.headline}</strong>
                      {onUndoRun && undoRunId && diffRunId === undoRunId && !alreadyUndone && (
                        <button
                          type="button"
                          className="diff-undo-button"
                          disabled={isSending}
                          onClick={() => onUndoRun(diffRunId)}
                          title="撤销此轮修改并恢复上一版行程"
                        >
                          <RotateCcw size={13} />
                          撤销此改
                        </button>
                      )}
                      <MagneticButton type="button" className="diff-jump-button" maxShift={4} onClick={onOpenItinerary}>
                        <MapPin size={13} />
                        查看更新后的行程
                      </MagneticButton>
                    </div>
                    {diff.items.length > 0 && (
                      <ul className="validator-diff-list">
                        {diff.items.map((entry, entryIdx) => (
                          <li key={`${entry.section}-${entryIdx}`}>
                            <Check size={13} aria-hidden="true" />
                            <span>{entry.detail}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                    {(diff.budgetBefore !== undefined || diff.budgetAfter !== undefined) &&
                      diff.budgetBefore !== diff.budgetAfter && (
                        <p className="validator-diff-budget">
                          总预算口径：
                          {diff.budgetBefore !== null && diff.budgetBefore !== undefined
                            ? formatCurrency(diff.budgetBefore)
                            : "待定"}
                          {" → "}
                          {diff.budgetAfter !== null && diff.budgetAfter !== undefined
                            ? formatCurrency(diff.budgetAfter)
                            : "待定"}
                        </p>
                      )}
                  </section>
                </SpotlightCard>
              </div>
            );
          }
          return null;
        };

        return (
          <section className="chat-round" key={round.key} data-latest={round.isLatest ? "true" : "false"}>
            {round.user && (
              <div className="message-user-lane">
                <article className="message-row message-user">
                  <div className="message-body">
                    <div className="message-meta">
                      <strong>你</strong>
                      {round.user.replyTo && <span className="reply-kind-tag">回复结果</span>}
                      <time>{round.user.createdAt}</time>
                    </div>
                    {round.user.replyTo && (
                      onLocateEvidence ? (
                        <button
                          type="button"
                          className="user-reply-quote is-clickable"
                          aria-label="定位引用的工具结果"
                          onClick={() =>
                            onLocateEvidence({
                              callId: round.user?.replyTo?.callId,
                              persona: round.user?.replyTo?.persona,
                            })
                          }
                        >
                          <CornerUpLeft size={12} />
                          <span>{round.user.replyTo.summary}</span>
                        </button>
                      ) : (
                        <div className="user-reply-quote" aria-label="引用的工具结果">
                          <CornerUpLeft size={12} />
                          <span>{round.user.replyTo.summary}</span>
                        </div>
                      )
                    )}
                    <ContextMenu
                      ariaLabel="消息快捷菜单"
                      actions={[
                        {
                          id: "copy-user-msg",
                          label: "复制提问",
                          onSelect: () => {
                            void navigator.clipboard?.writeText(displayTravelRequest(round.user!.content));
                            pushToast({ title: "已复制提问内容", tone: "info" });
                          },
                        },
                      ]}
                    >
                      <p className="user-copy">
                        <MentionText text={displayTravelRequest(round.user.content)} />
                      </p>
                    </ContextMenu>
                  </div>
                </article>
                <GroupMemberAvatar persona="我" className="user-avatar" />
              </div>
            )}

            {feedItems.map((item, idx) => renderFeedItem(item, idx, "pre"))}

            {lastReasoningIndex < 0 && hasStreamingReasoning && (
              <ReasoningTraceBlock
                roundKey={`${round.key}-stream`}
                isLatest={round.isLatest}
                reasoningEvents={[]}
                streamingThinking={streamingThinking}
                isSending={isSending}
              />
            )}

            {round.assistant.map((assistantMsg) => {
              const isFailedTurn =
                isFailedRunStatus(runStatus) &&
                (assistantMsg.runId ? assistantMsg.runId === runId : round.isLatest);
              return (
              <article className="message-row message-assistant" key={assistantMsg.id}>
                <GroupMemberAvatar persona="旅程助手" className="assistant-avatar" />
                <div className="message-body">
                  <div className="message-meta">
                    <strong>旅程助手</strong>
                    <time>{assistantMsg.createdAt}</time>
                  </div>
                  <ContextMenu
                    ariaLabel="助手回复快捷菜单"
                    actions={[
                      {
                        id: "copy-assistant-msg",
                        label: "复制回复全文",
                        onSelect: () => {
                          void navigator.clipboard?.writeText(assistantMsg.content);
                          pushToast({ title: "已复制行程回复", tone: "success" });
                        },
                      },
                      {
                        id: "quote-assistant-msg",
                        label: "引用此回复追问",
                        onSelect: () => {
                          const brief = assistantMsg.content.replace(/\s+/g, " ").trim().slice(0, 72);
                          onReply({
                            cardType: "assistant",
                            persona: "旅程助手",
                            itemLabel: "行程建议",
                            summary: brief ? `旅程助手：${brief}` : "旅程助手回复",
                          });
                        },
                      },
                      ...(isFailedTurn
                        ? []
                        : [
                            {
                              id: "open-itinerary-from-msg",
                              label: "打开完整行程看板",
                              dividerBefore: true,
                              onSelect: onOpenItinerary,
                            },
                          ]),
                    ]}
                  >
                    <div className="assistant-bubble">
                      <MarkdownAnswer
                        content={sanitizeFailedAssistantAnswer(
                          assistantMsg.content,
                          isFailedTurn,
                        )}
                      />
                    </div>
                  </ContextMenu>
                </div>
              </article>
              );
            })}

            {postFeedItems.length > 0 && (
              <div className="background-enrichment-feed" data-background-enrichment="true">
                <div className="bg-enrichment-divider">
                  <span className="bg-enrichment-tag">后台攻略补充</span>
                </div>
                {postFeedItems.map((item, idx) => renderFeedItem(item, idx, "post"))}
              </div>
            )}

            {round.isLatest && isSending && (
              streamingAnswer ? (
                <div className="message-row message-assistant" aria-busy="true">
                  <GroupMemberAvatar persona="本地模型" className="assistant-avatar" />
                  <div className="message-body">
                    <div className="message-meta">
                      <strong>本地模型</strong>
                      <span className="thinking-label">
                        {runProgress?.phase === "itinerary" ? "正文已生成 · 详情整理中" : "正在撰写 · 完成后校验"}
                      </span>
                    </div>
                    <div className="streaming-answer assistant-bubble">
                      <MarkdownAnswer content={streamingAnswer} />
                      <p className="streaming-progress" role="status">
                        {runProgress?.phase === "itinerary"
                          ? "正文已生成，正在整理每天安排、交通和预算；完成后自动展示。"
                          : runProgress?.phase === "validating"
                            ? "正在核验行程，完成后自动展示。"
                            : "正在生成回答…"}
                        <span aria-hidden="true">已用时 {formatElapsed(elapsedMs)}</span>
                      </p>
                    </div>
                  </div>
                </div>
              ) : activeWorker ? (
                <div className="group-msg-row group-typing-row" aria-busy="true" aria-live="polite">
                  <BotAvatar persona={activeWorker.persona} tone={activeWorker.tone} />
                  <div className="group-msg-bubble group-typing-bubble">
                    <div className="group-msg-head">
                      <span className={`persona-badge tone-${activeWorker.tone}`}>{activeWorker.persona}</span>
                      <span className="group-tool-role">{activeWorker.role}</span>
                      <span className="group-tool-latency">{formatElapsed(activeWorker.elapsedMs)}</span>
                    </div>
                    <div className="group-typing-line">
                      <div className="thinking" aria-hidden="true">
                        <i />
                        <i />
                        <i />
                      </div>
                      <span>正在{activeWorker.task.replace(/^正在/, "")}…</span>
                    </div>
                  </div>
                </div>
              ) : null
            )}
          </section>
        );
      })}
    </div>
  );
}
