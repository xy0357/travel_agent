import { useState } from "react";
import {
  AlertTriangle,
  BookmarkCheck,
  BookmarkPlus,
  CalendarDays,
  Check,
  ChevronDown,
  Clock,
  Download,
  GripVertical,
  Loader2,
  MapPin,
  Maximize2,
  Navigation,
  PanelRightClose,
  Share2,
  Sparkles,
  TrainFront,
  WalletCards,
} from "lucide-react";
import { MiniRouteMap } from "./MiniRouteMap";
import { ShareCardDialog } from "./ShareCardDialog";
import { AnimatedCounter, ContextMenu, ExpandableCard, SegmentedControl, SkeletonCard, SmartPopover } from "./motion";
import { pushToast } from "../lib/motionPrimitives";
import type { BudgetItem, GuideHighlight, Itinerary, TransportLeg } from "../types";
import type { InspectorTab } from "./TripDetails";
import { api } from "../lib/api";
import { formatCurrency } from "../lib/format";
import { isFailedRunStatus } from "../lib/failedDraft";
import { adoptPromptForHighlight, guideCategoryLabel, legPending, pendingSectionLabel } from "../lib/groupChat";
import { buildAdoptKey } from "../lib/steerQueue";
import { isRainyDay, rainyPlanBPrompt } from "../lib/itineraryCompare";
import { toolSpeakerPersona } from "../lib/toolLabel";
import {
  buildCrossDayMovePrompt,
  buildReorderPrompt,
  buildWishlistAddPrompt,
  getActiveDrag,
  inferWishlistCategory,
  readDroppedDrag,
  setActiveDrag,
  startNativeDrag,
} from "../lib/workspace";
import type { AddWishlistInput } from "../features/workbench/useWishlist";

type DockTab = "overview" | "transport" | "days" | "budget";

function legLocateTarget(leg: TransportLeg): { callId?: string; persona: string } {
  const persona = leg.sourceTool
    ? toolSpeakerPersona(leg.sourceTool).name
    : /rail|高铁|动车|火车|铁路/i.test(leg.mode)
      ? "12306"
      : "高德地图";
  return { callId: leg.sourceCallId, persona };
}

function budgetLocateTarget(row: BudgetItem): { callId?: string; persona: string } {
  const first = row.sources?.[0];
  const persona = first?.tool
    ? toolSpeakerPersona(first.tool).name
    : /火车|高铁|铁路|车票/.test(row.label)
      ? "12306"
      : /地铁|打车|公交|接驳|市内交通/.test(row.label)
        ? "高德地图"
        : "校验器";
  return { callId: first?.evidenceId, persona };
}

const isEditableDayItem = (item: Itinerary["days"][number]["items"][number]) =>
  !item.fixedTime &&
  !["rail", "train", "transport", "flight", "stay", "lodging", "hotel"].includes(
    (item.kind ?? "").toLowerCase(),
  );

export function LiveItineraryContent({
  itinerary,
  isUpdating,
  pendingSections,
  runId,
  runStatus,
  guideHighlights = [],
  wishlistNames,
  onAddToWishlist,
  onOpenInspector,
  onLocateEvidence,
  onAdoptHighlight,
  pendingAdoptKeys,
  onQuickEdit,
  onReplanFromNow,
}: {
  itinerary: Itinerary | null;
  isUpdating: boolean;
  pendingSections: string[];
  runId?: string | null;
  runStatus?: string;
  guideHighlights?: GuideHighlight[];
  wishlistNames?: Set<string>;
  onAddToWishlist?: (input: AddWishlistInput) => void;
  onOpenInspector: (tab?: InspectorTab, options?: { portable?: boolean; mapEntryId?: string | null }) => void;
  onLocateEvidence?: (target: { callId?: string; persona?: string }) => void;
  onAdoptHighlight?: (highlight: GuideHighlight) => void;
  pendingAdoptKeys?: ReadonlySet<string>;
  onQuickEdit?: (prompt: string) => void;
  onReplanFromNow?: (input: { dayIndex: number; currentTime?: string; skipTitles?: string[]; reason?: string }) => void;
}) {
  const nowDate = new Date();
  const defaultClock = `${String(nowDate.getHours()).padStart(2, "0")}:${String(nowDate.getMinutes()).padStart(2, "0")}`;
  const [tab, setTab] = useState<DockTab>("overview");
  const [dragHoverDay, setDragHoverDay] = useState<number | null>(null);
  const [dragHoverItem, setDragHoverItem] = useState<{ dayIndex: number; itemIndex: number; pos: "before" | "after" } | null>(null);
  const [shareScope, setShareScope] = useState<"all" | number | null>(null);
  const [replanDay, setReplanDay] = useState<number | null>(null);
  const [replanClock, setReplanClock] = useState(defaultClock);
  const [replanReason, setReplanReason] = useState("");
  const [replanSkip, setReplanSkip] = useState<string[]>([]);
  const [collapsedDays, setCollapsedDays] = useState<Record<number, boolean>>({});
  const budgetPending = isUpdating && (pendingSections.includes("budget") || pendingSections.includes("itinerary"));

  if (!itinerary) {
    return (
      <div className="dock-empty">
        <MapPin size={22} />
        <p>正在结合多方工具查询生成初版行程，完成后会自动切到这里展示概览、车次与预算。</p>
        {isUpdating && (
          <div style={{ width: "100%", marginTop: "8px" }}>
            <SkeletonCard lines={3} />
          </div>
        )}
      </div>
    );
  }

  if (isFailedRunStatus(runStatus)) {
    return (
      <div className="dock-failed-draft" role="status">
        <div className="dock-failed-draft-head">
          <AlertTriangle size={18} />
          <div>
            <strong>{itinerary.destination} · 未通过校验草稿</strong>
            <small>{itinerary.dateRange}</small>
          </div>
        </div>
        <p>本次规划未能通过一致性校验，未生成可用行程与参考预算；右侧仅保留待确认记录，请在上方点击「重试原需求」重新生成。</p>
        {itinerary.unconfirmed.length > 0 && (
          <ul className="dock-failed-draft-list">
            {itinerary.unconfirmed.slice(0, 5).map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        )}
        <button
          type="button"
          className="dock-failed-draft-btn"
          onClick={() => onOpenInspector("sources")}
        >
          查看校验与待确认详情
        </button>
      </div>
    );
  }

  return (
    <>
      <div className="dock-itinerary-summary-head">
        <strong>{itinerary.destination} · {itinerary.days.length} 天</strong>
        <small>{itinerary.dateRange}</small>
      </div>
      <SegmentedControl
        className="dock-tabs"
        ariaLabel="当前行程分页"
        value={tab}
        onChange={setTab}
        options={[
          { id: "overview", label: "概览" },
          { id: "transport", label: "交通" },
          { id: "days", label: "日程" },
          { id: "budget", label: "预算" },
        ]}
      />

      <div className="dock-body">
        {tab === "overview" && (
          <div className="dock-overview">
            <MiniRouteMap
              itinerary={itinerary}
              onOpenMap={(entryId) => onOpenInspector("map", { mapEntryId: entryId ?? null })}
            />
            <div className="dock-stats">
              <div>
                <span>预计花费</span>
                <strong>
                  {itinerary.estimatedCost === null ? (
                    "待定"
                  ) : (
                    <AnimatedCounter value={itinerary.estimatedCost} formatter={formatCurrency} />
                  )}
                </strong>
                {budgetPending && <em className="pending-tag">重新查询中</em>}
              </div>
              <div>
                <span>预算上限</span>
                <strong>
                  {itinerary.budget === null ? (
                    "未设限"
                  ) : (
                    <AnimatedCounter value={itinerary.budget} formatter={formatCurrency} />
                  )}
                </strong>
              </div>
            </div>
            <p className="dock-summary">{itinerary.summary}</p>
            {itinerary.transport.length > 0 && (
              <ExpandableCard
                title="核心交通"
                subtitle={`${itinerary.transport.length} 段交通方案`}
                defaultExpanded
              >
                <div className="dock-section" style={{ marginTop: "4px" }}>
                  <ul>
                    {itinerary.transport.map((leg, index) => {
                      const pending = isUpdating && legPending(leg, index, itinerary.transport.length, pendingSections);
                      const locate = legLocateTarget(leg);
                      return (
                        <li key={`${leg.from}-${leg.to}-${index}`} className={pending ? "is-pending" : ""}>
                          {onLocateEvidence ? (
                            <button
                              type="button"
                              className="dock-row-interactive"
                              onClick={() => onLocateEvidence(locate)}
                              title="在左侧群聊定位此段交通来源"
                            >
                              <div className="dock-leg-top">
                                <strong>
                                  <TrainFront size={13} />
                                  {leg.from} → {leg.to}
                                </strong>
                                {pending ? (
                                  <span className="pending-tag">重新查询中</span>
                                ) : (
                                  leg.cost !== undefined && <span className="inline-price">{formatCurrency(leg.cost)}</span>
                                )}
                              </div>
                              <small>{leg.mode}{leg.duration ? ` · ${leg.duration}` : ""} · 点击溯源</small>
                            </button>
                          ) : (
                            <>
                              <div className="dock-leg-top">
                                <strong>
                                  <TrainFront size={13} />
                                  {leg.from} → {leg.to}
                                </strong>
                                {pending ? (
                                  <span className="pending-tag">重新查询中</span>
                                ) : (
                                  leg.cost !== undefined && <span className="inline-price">{formatCurrency(leg.cost)}</span>
                                )}
                              </div>
                              <small>{leg.mode}{leg.duration ? ` · ${leg.duration}` : ""}</small>
                            </>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </div>
              </ExpandableCard>
            )}
            <div className="dock-quick-actions">
              <button type="button" onClick={() => onOpenInspector("map")}>
                <MapPin size={14} />
                完整地图
              </button>
              <button type="button" onClick={() => onOpenInspector("days", { portable: true })}>
                <Navigation size={14} />
                便携伴游
              </button>
              <SmartPopover
                preferred="top"
                ariaLabel="分享与导出行程"
                trigger={({ toggle }) => (
                  <button type="button" onClick={toggle}>
                    <Share2 size={14} />
                    <span>分享与导出</span>
                  </button>
                )}
              >
                {({ close }) => (
                  <div className="apple-popover-actions">
                    <button
                      type="button"
                      className="apple-popover-action"
                      onClick={() => {
                        close();
                        setShareScope("all");
                      }}
                    >
                      <Share2 size={14} />
                      <span>生成微信长图</span>
                    </button>
                    {runId && (
                      <>
                        <a className="apple-popover-action" href={api.exportItineraryUrl(runId, "ics")} download>
                          <CalendarDays size={14} />
                          <span>导出日历 .ics</span>
                        </a>
                        <a className="apple-popover-action" href={api.exportItineraryUrl(runId, "booking-ics")} download>
                          <CalendarDays size={14} />
                          <span>导出放票提醒 .ics</span>
                        </a>
                        <a className="apple-popover-action" href={api.exportItineraryUrl(runId, "markdown")} download>
                          <Download size={14} />
                          <span>导出 Markdown</span>
                        </a>
                        <a className="apple-popover-action" href={api.exportItineraryUrl(runId, "html")} download>
                          <Download size={14} />
                          <span>离线 HTML 路书</span>
                        </a>
                      </>
                    )}
                    <button
                      type="button"
                      className="apple-popover-action"
                      onClick={() => {
                        close();
                        onOpenInspector("sources");
                      }}
                    >
                      <span>查看来源核验</span>
                    </button>
                  </div>
                )}
              </SmartPopover>
            </div>
            {guideHighlights.length > 0 && (
              <ExpandableCard
                className="dock-guide-panel"
                defaultExpanded
                title={
                  <span style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
                    <Sparkles size={13} aria-hidden="true" />
                    攻略避坑与顺路推荐
                  </span>
                }
                badge={<span className="dock-guide-count">{guideHighlights.length} 条</span>}
              >
                <ul className="dock-guide-list">
                  {guideHighlights.map((hl) => (
                    <li key={hl.id} className={`dock-guide-item cat-${hl.category}`}>
                      <div className="dock-guide-meta">
                        <span className={`dock-guide-chip cat-${hl.category}`}>
                          {guideCategoryLabel(hl.category)}
                        </span>
                        <span className="dock-guide-persona">{hl.persona}</span>
                      </div>
                      <strong>{hl.title}</strong>
                      {hl.summary && hl.summary !== hl.title && <p>{hl.summary}</p>}
                      <div className="dock-guide-actions">
                        {onLocateEvidence && (
                          <button
                            type="button"
                            className="dock-guide-btn"
                            onClick={() => onLocateEvidence({ callId: hl.callId, persona: hl.persona })}
                          >
                            定位来源
                          </button>
                        )}
                        {onAddToWishlist && (hl.adoptLabel || hl.title) && (() => {
                          const label = (hl.adoptLabel || hl.title).trim();
                          const saved = wishlistNames?.has(label.toLowerCase());
                          return (
                            <button
                              type="button"
                              className={`dock-guide-btn ${saved ? "is-saved" : ""}`}
                              onClick={() =>
                                onAddToWishlist({
                                  name: label,
                                  category: hl.category === "food" ? "food" : inferWishlistCategory(label, hl.summary),
                                  source_persona: hl.persona,
                                  note: hl.summary,
                                })
                              }
                            >
                              {saved ? <BookmarkCheck size={12} /> : <BookmarkPlus size={12} />}
                              {saved ? "已在候选池" : "加入候选池"}
                            </button>
                          );
                        })()}
                        {hl.adoptable && onAdoptHighlight && (() => {
                          const hlKey = buildAdoptKey(
                            {
                              callId: hl.callId,
                              persona: hl.persona,
                              cardType: hl.persona === "小红书" ? "rednote" : "diandian",
                              itemLabel: hl.adoptLabel || hl.title,
                              summary: `${hl.persona} · ${hl.title}`.slice(0, 300),
                            },
                            adoptPromptForHighlight(hl),
                          );
                          const pending = Boolean(pendingAdoptKeys?.has(hlKey));
                          return (
                            <button
                              type="button"
                              className="dock-guide-btn is-primary"
                              disabled={pending}
                              onClick={() => onAdoptHighlight(hl)}
                            >
                              <Check size={12} />
                              {pending ? "待接管…" : "并入行程"}
                            </button>
                          );
                        })()}
                      </div>
                    </li>
                  ))}
                </ul>
              </ExpandableCard>
            )}
          </div>
        )}

        {tab === "transport" && (
          <ul className="dock-list">
            {itinerary.transport.map((leg, index) => {
              const pending = isUpdating && legPending(leg, index, itinerary.transport.length, pendingSections);
              const locate = legLocateTarget(leg);
              return (
                <li key={`${leg.from}-${leg.to}-${index}`} className={pending ? "is-pending" : ""}>
                  {onLocateEvidence ? (
                    <button
                      type="button"
                      className="dock-row-interactive"
                      onClick={() => onLocateEvidence(locate)}
                      title="在左侧群聊定位此段交通来源"
                    >
                      <div className="dock-leg-top">
                        <strong>{leg.from} → {leg.to}</strong>
                        {pending ? (
                          <span className="pending-tag">重新查询中</span>
                        ) : (
                          leg.cost !== undefined && <span className="inline-price">{formatCurrency(leg.cost)}</span>
                        )}
                      </div>
                      <small>{leg.mode} · {leg.duration} · 点击定位证据</small>
                      <p>{leg.detail}</p>
                    </button>
                  ) : (
                    <>
                      <div className="dock-leg-top">
                        <strong>{leg.from} → {leg.to}</strong>
                        {pending ? (
                          <span className="pending-tag">重新查询中</span>
                        ) : (
                          leg.cost !== undefined && <span className="inline-price">{formatCurrency(leg.cost)}</span>
                        )}
                      </div>
                      <small>{leg.mode} · {leg.duration}</small>
                      <p>{leg.detail}</p>
                    </>
                  )}
                </li>
              );
            })}
            {!itinerary.transport.length && <li className="dock-muted">暂无城际或市内接驳段</li>}
          </ul>
        )}

        {tab === "days" && (
          <div className="dock-days">
            {onQuickEdit && itinerary.days.length > 0 && (
              <p className="dnd-hint">可拖拽景点/美食在同一天内调顺序，或拖到另一天排程</p>
            )}
            {itinerary.days.map((day, index) => (
              <section
                key={`${day.date}-${index}`}
                data-drop-day={index}
                className={dragHoverDay === index ? "is-drop-target" : ""}
                onDragOver={(event) => {
                  if (!onQuickEdit || isUpdating) return;
                  const active = getActiveDrag();
                  if (!active && !event.dataTransfer?.types?.length) return;
                  event.preventDefault();
                  setDragHoverDay(index);
                }}
                onDragLeave={() => {
                  setDragHoverDay((cur) => (cur === index ? null : cur));
                }}
                onDrop={(event) => {
                  setDragHoverDay(null);
                  setDragHoverItem(null);
                  if (!onQuickEdit || isUpdating) return;
                  const payload = readDroppedDrag(event);
                  setActiveDrag(null);
                  if (!payload) return;
                  event.preventDefault();
                  if (payload.kind === "wishlist-item") {
                    onQuickEdit(buildWishlistAddPrompt(payload.item, index));
                  } else if (payload.kind === "itinerary-item" && payload.dayIndex !== index) {
                    onQuickEdit(buildCrossDayMovePrompt(payload.dayIndex, payload.title, index));
                    pushToast({ title: `已将「${payload.title}」移至第 ${index + 1} 天`, tone: "info" });
                  }
                }}
              >
                <div className="dock-day-head">
                  <strong>
                    <CalendarDays size={13} />
                    第 {index + 1} 天 · {day.date}
                  </strong>
                  <div className="dock-day-head-meta">
                    <button
                      type="button"
                      className="day-card-collapse-btn"
                      aria-expanded={!collapsedDays[index]}
                      onClick={() =>
                        setCollapsedDays((prev) => ({ ...prev, [index]: !prev[index] }))
                      }
                    >
                      <ChevronDown size={12} />
                      <span>{collapsedDays[index] ? `展开 ${day.items.length} 项` : "收起"}</span>
                    </button>
                    {isUpdating && pendingSections.includes("days") && <span className="pending-tag">重排中</span>}
                    {!isUpdating && (onQuickEdit || onReplanFromNow) && (
                      <div className="dock-day-actions">
                        {onReplanFromNow && (
                          <button
                            type="button"
                            className="quick-edit-chip is-emergency"
                            onClick={() => {
                              setReplanDay((cur) => (cur === index ? null : index));
                              setReplanReason("");
                              setReplanSkip([]);
                            }}
                          >
                            <Clock size={11} />
                            从现在重排
                          </button>
                        )}
                        {onQuickEdit && (
                          <button
                            type="button"
                            className="quick-edit-chip"
                            onClick={() => onQuickEdit(`@本地模型 第${index + 1}天顺路重排`)}
                          >
                            顺路重排
                          </button>
                        )}
                        {onQuickEdit && isRainyDay(day) && (
                          <button
                            type="button"
                            className="quick-edit-chip is-rainy"
                            onClick={() => onQuickEdit(rainyPlanBPrompt(day, index))}
                          >
                            雨天 Plan B
                          </button>
                        )}
                        {onQuickEdit && index + 1 < itinerary.days.length && (
                          <button
                            type="button"
                            className="quick-edit-chip"
                            onClick={() => onQuickEdit(`@本地模型 第${index + 1}天和第${index + 2}天互换`)}
                          >
                            与第{index + 2}天互换
                          </button>
                        )}
                        <button
                          type="button"
                          className="quick-edit-chip"
                          onClick={() => setShareScope(index)}
                        >
                          分享本日
                        </button>
                      </div>
                    )}
                  </div>
                </div>
                {replanDay === index && onReplanFromNow && (
                  <div className="emergency-replan-box" role="region" aria-label={`第 ${index + 1} 天应急重排`}>
                    <div className="emergency-replan-row">
                      <label>
                        当前
                        <input
                          type="time"
                          value={replanClock}
                          onChange={(e) => setReplanClock(e.target.value)}
                        />
                      </label>
                      <input
                        type="text"
                        className="emergency-replan-reason"
                        value={replanReason}
                        placeholder="原因（如下雨、堵车）"
                        onChange={(e) => setReplanReason(e.target.value)}
                      />
                    </div>
                    {day.items.some(isEditableDayItem) && (
                      <div className="emergency-replan-skips">
                        <span>跳过：</span>
                        {day.items.filter(isEditableDayItem).map((it, skipIdx) => {
                          const skipKey = `${skipIdx}:${it.title}`;
                          const checked = replanSkip.includes(skipKey);
                          return (
                            <label key={skipKey} className="emergency-skip-chip">
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() =>
                                  setReplanSkip((prev) =>
                                    checked ? prev.filter((t) => t !== skipKey) : [...prev, skipKey],
                                  )
                                }
                              />
                              <span>{it.title}</span>
                            </label>
                          );
                        })}
                      </div>
                    )}
                    <div className="emergency-replan-actions">
                      <button
                        type="button"
                        className="emergency-replan-submit"
                        disabled={isUpdating}
                        onClick={() => {
                          onReplanFromNow({
                            dayIndex: index,
                            currentTime: replanClock,
                            skipTitles: [...new Set(replanSkip.map((entry) => entry.replace(/^\d+:/, "")))],
                            reason: replanReason.trim() || undefined,
                          });
                          setReplanDay(null);
                        }}
                      >
                        确认重排
                      </button>
                      <button type="button" className="emergency-replan-cancel" onClick={() => setReplanDay(null)}>
                        取消
                      </button>
                    </div>
                  </div>
                )}
                <div
                  className={`expandable-card-body ${!collapsedDays[index] ? "is-open" : ""}`}
                  aria-hidden={Boolean(collapsedDays[index])}
                >
                  <div className="expandable-card-inner">
                    <ul>
                      {day.items.map((item, itemIdx) => {
                    const canDrag = Boolean(onQuickEdit && !isUpdating && isEditableDayItem(item));
                    const dropMark =
                      dragHoverItem && dragHoverItem.dayIndex === index && dragHoverItem.itemIndex === itemIdx
                        ? `is-drop-${dragHoverItem.pos}`
                        : "";
                    return (
                    <li
                      key={`${day.date}-${itemIdx}-${item.title}-${item.start ?? ""}`}
                      className={`${canDrag ? "is-draggable" : ""} ${dropMark}`.trim()}
                      draggable={canDrag}
                      data-draggable-item={canDrag ? item.title : undefined}
                      data-day-index={index}
                      onDragStart={(event) => {
                        if (!canDrag) return;
                        startNativeDrag(event, {
                          kind: "itinerary-item",
                          dayIndex: index,
                          itemIndex: itemIdx,
                          title: item.title,
                        });
                      }}
                      onDragEnd={() => {
                        setActiveDrag(null);
                        setDragHoverDay(null);
                        setDragHoverItem(null);
                      }}
                      onDragOver={(event) => {
                        if (!canDrag || !onQuickEdit || isUpdating) return;
                        const active = getActiveDrag();
                        if (active?.kind !== "itinerary-item") return;
                        if (active.dayIndex === index && active.itemIndex === itemIdx) return;
                        event.preventDefault();
                        if (active.dayIndex === index) {
                          const rect = event.currentTarget.getBoundingClientRect();
                          const pos = event.clientY < rect.top + rect.height / 2 ? "before" : "after";
                          setDragHoverItem({ dayIndex: index, itemIndex: itemIdx, pos });
                        }
                      }}
                      onDrop={(event) => {
                        const hoverSnapshot = dragHoverItem;
                        setDragHoverDay(null);
                        setDragHoverItem(null);
                        if (!canDrag || !onQuickEdit || isUpdating) return;
                        const payload = readDroppedDrag(event);
                        setActiveDrag(null);
                        if (!payload || payload.kind !== "itinerary-item") return;
                        if (payload.dayIndex === index && payload.itemIndex !== itemIdx) {
                          event.preventDefault();
                          event.stopPropagation();
                          const pos =
                            hoverSnapshot && hoverSnapshot.dayIndex === index && hoverSnapshot.itemIndex === itemIdx
                              ? hoverSnapshot.pos
                              : payload.itemIndex > itemIdx
                                ? "before"
                                : "after";
                          onQuickEdit(buildReorderPrompt(index, payload.title, item.title, pos));
                          pushToast({ title: "已提交日程调整", description: payload.title, tone: "info" });
                        }
                      }}
                    >
                      <ContextMenu
                        ariaLabel={`${item.title} 快捷菜单`}
                        actions={[
                          ...(onQuickEdit && !isUpdating && isEditableDayItem(item)
                            ? [
                                {
                                  id: "dock-plus-30",
                                  label: "延长 30 分钟",
                                  icon: <Clock size={12} />,
                                  onSelect: () => onQuickEdit(`@本地模型 ${item.title}延长30分钟`),
                                },
                                {
                                  id: "dock-minus-30",
                                  label: "缩短 30 分钟",
                                  icon: <Clock size={12} />,
                                  onSelect: () => onQuickEdit(`@本地模型 ${item.title}缩短30分钟`),
                                },
                              ]
                            : []),
                          {
                            id: "dock-open-days",
                            label: "在完整日程中查看",
                            icon: <Maximize2 size={12} />,
                            onSelect: () => onOpenInspector("days"),
                          },
                          ...(onQuickEdit && !isUpdating && isEditableDayItem(item)
                            ? [
                                {
                                  id: "dock-remove",
                                  label: "从日程中移除",
                                  danger: true,
                                  dividerBefore: true,
                                  onSelect: () => onQuickEdit(`@本地模型 去掉${item.title}`),
                                },
                              ]
                            : []),
                        ]}
                      >
                        <div className="dock-day-item-main">
                          {canDrag && (
                            <span className="drag-handle" aria-hidden="true" title="拖拽调整顺序或移到其他天">
                              <GripVertical size={13} />
                            </span>
                          )}
                          <span>{item.start ?? "全天"}</span>
                          <strong>{item.title}</strong>
                        </div>
                        {onQuickEdit && !isUpdating && isEditableDayItem(item) && (
                          <div className="item-quick-actions">
                            <button
                              type="button"
                              className="item-quick-btn"
                              onClick={() => onQuickEdit(`@本地模型 ${item.title}延长30分钟`)}
                            >
                              +30分
                            </button>
                            <button
                              type="button"
                              className="item-quick-btn"
                              onClick={() => onQuickEdit(`@本地模型 ${item.title}缩短30分钟`)}
                            >
                              -30分
                            </button>
                            <button
                              type="button"
                              className="item-quick-btn is-danger"
                              onClick={() => onQuickEdit(`@本地模型 去掉${item.title}`)}
                            >
                              移除
                            </button>
                          </div>
                        )}
                      </ContextMenu>
                    </li>
                    );
                  })}
                    </ul>
                  </div>
                </div>
              </section>
            ))}
          </div>
        )}

        {tab === "budget" && (
          <div className="dock-budget">
            <div className="dock-budget-total">
              <div>
                <span><WalletCards size={14} /> 当前小计</span>
                <strong>
                  {itinerary.estimatedCost === null ? "待定" : formatCurrency(itinerary.estimatedCost)}
                </strong>
              </div>
              {budgetPending && <span className="pending-tag">重新查询中</span>}
            </div>
            <ul className="dock-list">
              {itinerary.budgetBreakdown.map((row, index) => {
                const locate = budgetLocateTarget(row);
                return (
                  <li key={row.id ?? `${row.label}-${index}`}>
                    {onLocateEvidence ? (
                      <button
                        type="button"
                        className="dock-row-interactive"
                        onClick={() => onLocateEvidence(locate)}
                        title="在左侧群聊定位预算关联消息"
                      >
                        <div className="dock-leg-top">
                          <span>{row.label}</span>
                          <strong>{row.value === null ? "待定" : formatCurrency(row.value)}</strong>
                        </div>
                        {row.calculation && <small>{row.calculation}</small>}
                      </button>
                    ) : (
                      <>
                        <div className="dock-leg-top">
                          <span>{row.label}</span>
                          <strong>{row.value === null ? "待定" : formatCurrency(row.value)}</strong>
                        </div>
                        {row.calculation && <small>{row.calculation}</small>}
                      </>
                    )}
                  </li>
                );
              })}
            </ul>
          </div>
        )}
      </div>
      <ShareCardDialog
        open={shareScope !== null}
        itinerary={itinerary}
        initialScope={shareScope ?? "all"}
        onClose={() => setShareScope(null)}
      />
    </>
  );
}

export function LiveItineraryDock({
  itinerary,
  isUpdating,
  pendingSections,
  runId,
  runStatus,
  guideHighlights,
  wishlistNames,
  onAddToWishlist,
  onOpenInspector,
  onLocateEvidence,
  onAdoptHighlight,
  pendingAdoptKeys,
  onQuickEdit,
  onReplanFromNow,
  onHide,
}: {
  itinerary: Itinerary | null;
  isUpdating: boolean;
  pendingSections: string[];
  runId?: string | null;
  runStatus?: string;
  guideHighlights?: GuideHighlight[];
  wishlistNames?: Set<string>;
  onAddToWishlist?: (input: AddWishlistInput) => void;
  onOpenInspector: (tab?: InspectorTab, options?: { portable?: boolean; mapEntryId?: string | null }) => void;
  onLocateEvidence?: (target: { callId?: string; persona?: string }) => void;
  onAdoptHighlight?: (highlight: GuideHighlight) => void;
  pendingAdoptKeys?: ReadonlySet<string>;
  onQuickEdit?: (prompt: string) => void;
  onReplanFromNow?: (input: { dayIndex: number; currentTime?: string; skipTitles?: string[]; reason?: string }) => void;
  onHide: () => void;
}) {
  const pendingLabels = pendingSections.map(pendingSectionLabel);
  const failedDraft = isFailedRunStatus(runStatus);

  return (
    <aside className="live-itinerary-dock" aria-label="当前行程实时看板">
      <header className="dock-header">
        <div>
          <span className="dock-eyebrow">{failedDraft ? "草稿未通过校验" : "当前行程"}</span>
          <h2>{itinerary ? `${itinerary.destination} · ${itinerary.days.length} 天` : "行程准备中"}</h2>
          {itinerary && <small>{itinerary.dateRange}</small>}
        </div>
        <div className="dock-header-actions">
          <button
            type="button"
            className="dock-icon-btn"
            onClick={() => onOpenInspector(failedDraft ? "sources" : "overview")}
            title={failedDraft ? "查看校验与待确认详情" : "展开完整行程工作区"}
            aria-label={failedDraft ? "查看校验与待确认详情" : "展开完整行程工作区"}
          >
            <Maximize2 size={14} />
          </button>
          <button
            type="button"
            className="dock-icon-btn"
            onClick={onHide}
            title="收起右侧当前行程"
            aria-label="收起右侧当前行程"
          >
            <PanelRightClose size={14} />
          </button>
        </div>
      </header>

      {isUpdating && pendingLabels.length > 0 && (
        <div className="dock-updating-banner" role="status">
          <Loader2 size={14} className="is-spinning" />
          <span>重新查询中：{pendingLabels.join("、")}</span>
        </div>
      )}

      <LiveItineraryContent
        itinerary={itinerary}
        isUpdating={isUpdating}
        pendingSections={pendingSections}
        runId={runId}
        runStatus={runStatus}
        guideHighlights={guideHighlights}
        wishlistNames={wishlistNames}
        onAddToWishlist={onAddToWishlist}
        onOpenInspector={onOpenInspector}
        onLocateEvidence={onLocateEvidence}
        onAdoptHighlight={onAdoptHighlight}
        pendingAdoptKeys={pendingAdoptKeys}
        onQuickEdit={onQuickEdit}
        onReplanFromNow={onReplanFromNow}
      />
    </aside>
  );
}
