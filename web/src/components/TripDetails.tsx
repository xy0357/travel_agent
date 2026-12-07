import { lazy, Suspense, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  Activity,
  AlertTriangle,
  Bookmark,
  CalendarDays,
  ChevronDown,
  ChevronRight,
  Clock,
  Compass,
  FileCheck2,
  GripVertical,
  ListChecks,
  MapPin,
  PanelRight,
  Signpost,
  TrainFront,
  WalletCards,
  X,
} from "lucide-react";
import { AsyncPanel } from "./AsyncPanel";
import { ErrorBoundary } from "./ErrorBoundary";
import { NearbyDrawer } from "./NearbyDrawer";
import { WayfindingCardDialog } from "./WayfindingCardDialog";
import { AnimatedCounter, AnimatedProgress, ContextMenu, ExpandableCard, InlineEditable, SegmentedControl, runViewTransition } from "./motion";
import { pushToast } from "../lib/motionPrimitives";
import { WeatherQuery } from "./WeatherQuery";
import { RouteQuery } from "./RouteQuery";
import { DomesticInsightsPanel } from "./DomesticInsightsPanel";
import { formatDistanceMeters, haversineMeters, isValidGeo } from "../lib/mapGeometry";
import type { AddWishlistInput } from "../features/workbench/useWishlist";
import { api } from "../lib/api";
import type { FxRatesResponse } from "../lib/api";
import { formatCurrency } from "../lib/format";
import {
  REFERENCE_CURRENCIES,
  convertCnyToForeign,
  convertForeignToCny,
  detectCurrencyForDestination,
  formatForeignAmount,
} from "../lib/currency";
import { legPending, pendingSectionLabel } from "../lib/groupChat";
import { isRainyDay, rainyPlanBPrompt } from "../lib/itineraryCompare";
import {
  buildCrossDayMovePrompt,
  buildReorderPrompt,
  buildWishlistAddPrompt,
  getActiveDrag,
  readDroppedDrag,
  setActiveDrag,
  startNativeDrag,
} from "../lib/workspace";
import type { WishlistItem } from "../lib/workspace";
import { isFailedRunStatus } from "../lib/failedDraft";
import type { Itinerary, SourceKind } from "../types";

const ItineraryMap = lazy(() => import("./ItineraryMap").then(module => ({ default: module.ItineraryMap })));
const JourneyResearch = lazy(() => import("./JourneyResearch").then(module => ({ default: module.JourneyResearch })));
const FlightQuotes = lazy(() => import("./FlightQuotes").then(module => ({ default: module.FlightQuotes })));
const TripPreparation = lazy(() => import("./TripPreparation").then(module => ({ default: module.TripPreparation })));

export type InspectorTab = "overview" | "map" | "transport" | "days" | "budget" | "sources" | "prepare";

const sourceLabels: Record<SourceKind, string> = {
  tool: "工具核验",
  memory: "用户记忆",
  knowledge: "参考资料",
  inference: "推导",
};

export function InspectorFrame({ children }: { children: ReactNode }) {
  return <main id="itinerary-details" className="desktop-trip-workspace" aria-label="旅行工作区">{children}</main>;
}

function SourceBadge({ kind, label }: { kind: SourceKind; label?: string }) {
  return <span className={`source-badge source-${kind}`}>{label ?? sourceLabels[kind]}</span>;
}

type ItineraryPatchPayload = {
  title?: string;
  item_updates?: Array<{ day_index: number; item_index: number; tips: string }>;
};

type InlineItineraryUpdater = (
  updater: (current: Itinerary) => Itinerary,
  patch?: ItineraryPatchPayload,
) => void;

function OverviewTab({ itinerary, runId, isOffline = false, onTabChange, onInlineUpdate, onQuickEdit }: { itinerary: Itinerary; runId?: string | null; isOffline?: boolean; onTabChange: (tab: InspectorTab) => void; onInlineUpdate?: InlineItineraryUpdater; onQuickEdit?: (prompt: string) => void }) {
  const remaining = itinerary.budget !== null && itinerary.estimatedCost !== null
    ? itinerary.budget - itinerary.estimatedCost : null;
  const isOverBudget = remaining !== null && remaining < 0;
  const requiredCoverage = itinerary.transportCoverage?.filter(leg => leg.status !== "not_required") ?? [];
  const noRouteCount = itinerary.transportCoverage?.filter(leg => leg.status === "not_required").length ?? 0;
  const verifiedCoverage = requiredCoverage.filter(leg => leg.status === "verified").length;
  const selfArrangedCoverage = requiredCoverage.filter(leg => leg.status === "self_arranged").length;
  const locatedPlaces = itinerary.mapPlaces?.length ?? 0;
  const pendingPlaces = itinerary.mapPending?.length ?? 0;
  const routeCount = itinerary.transport.length;
  const completeFareCount = itinerary.transport.filter(leg => leg.costStatus === "complete").length;
  return (
    <div className="inspector-content">
      <div className="itinerary-hero">
        <h2>
          <InlineEditable
            value={itinerary.title}
            ariaLabel="行内编辑行程标题"
            disabled={!onInlineUpdate}
            onCommit={(nextTitle) => {
              onInlineUpdate?.((current) => ({ ...current, title: nextTitle }), { title: nextTitle });
            }}
          />
        </h2>
        <div className="itinerary-meta"><MapPin size={14} /> {itinerary.destination} · {itinerary.dateRange}</div>
        <p>{itinerary.summary}</p>
        <div className="hero-stats">
          <div><span>旅行者</span><strong>{itinerary.travelers === null ? "人数待确认" : `${itinerary.travelers} 人`}</strong></div>
          <div><span>预计花费</span><strong>{itinerary.estimatedCost === null ? "待估算" : <AnimatedCounter value={itinerary.estimatedCost} formatter={formatCurrency} />}</strong></div>
          <div><span>{isOverBudget ? "超出预算" : "预算余量"}</span><strong className={isOverBudget ? "text-red" : "text-positive"}>{itinerary.budget === null ? "未设上限" : remaining === null ? "待估算" : <AnimatedCounter value={Math.abs(remaining)} formatter={formatCurrency} />}</strong></div>
        </div>
      </div>
      <div className="quick-links">
        <button onClick={() => onTabChange("transport")}><TrainFront size={16} /><span>查看交通路线</span><ChevronRight size={15} /></button>
        <button onClick={() => onTabChange("days")}><CalendarDays size={16} /><span>{itinerary.days.length} 天时间轴</span><ChevronRight size={15} /></button>
      </div>
      <ExpandableCard
        title="资料核验进度"
        subtitle={`${locatedPlaces} 处定位 · ${requiredCoverage.length ? `${verifiedCoverage}/${requiredCoverage.length} 段路线已核验` : "待补充路线"}`}
        defaultExpanded
      >
        <section className="evidence-coverage" aria-label="资料核验进度" style={{ marginTop: "6px" }}><dl>
          <div className="evidence-coverage-row"><dt>地点坐标</dt><dd><button type="button" aria-label="查看地点定位情况" onClick={() => onTabChange("map")}><span>{locatedPlaces || pendingPlaces ? `${locatedPlaces} 处已定位 · ${pendingPlaces} 处待定位` : "未提供地点定位清单"}</span><ChevronRight size={15} aria-hidden="true" /></button></dd></div>
          <div className="evidence-coverage-row"><dt>完整交通</dt><dd><button type="button" aria-label="查看交通路线核验情况" onClick={() => onTabChange("transport")}><span>{itinerary.transportCoverage === undefined ? "完整路线清单未记录" : requiredCoverage.length ? `${verifiedCoverage}/${requiredCoverage.length} 段已核验` : "未记录需核验路线"}{selfArrangedCoverage ? ` · ${selfArrangedCoverage} 段自行衔接` : ""}{noRouteCount ? ` · ${noRouteCount} 段无需单独路线` : ""}</span><ChevronRight size={15} aria-hidden="true" /></button></dd></div>
          <div className="evidence-coverage-row"><dt>道路轨迹</dt><dd><button type="button" aria-label="查看地图路线资料" onClick={() => onTabChange("map")}><span>{itinerary.transport.filter(leg => leg.source.kind === "tool" && (leg.routeGeometry?.length ?? 0) >= 2).length} 段有真实路线资料</span><ChevronRight size={15} aria-hidden="true" /></button></dd></div>
          <div className="evidence-coverage-row"><dt>交通费用</dt><dd><button type="button" aria-label="查看交通费用" onClick={() => onTabChange("budget")}><span>{routeCount ? `${completeFareCount}/${routeCount} 段费用完整` : "没有交通费用条目"}</span><ChevronRight size={15} aria-hidden="true" /></button></dd></div>
        </dl><p>行程已生成与资料核验分别记录；有缺口时请查看地图、交通和来源页。</p></section>
      </ExpandableCard>
      {Boolean(itinerary.placeCoverage?.length) && <section className="place-evidence" aria-label="地点核验情况">
        <h3>地点核验</h3>
        <ul>{itinerary.placeCoverage?.map((place, index) => <li key={`${place.name}-${index}`}>
          <span>{place.parentName ? `${place.parentName} · ${place.name}` : place.name}{place.required ? " · 必去" : ""}</span>
          <small className={place.status === "pending" ? "place-evidence-pending" : undefined}>{place.status === "verified" ? "已定位" : "待定位"}</small>
        </li>)}</ul>
      </section>}
      <UnconfirmedList items={itinerary.unconfirmed} compact />
      <DomesticInsightsPanel mode="overview" runId={runId} isOffline={isOffline} onQuickEdit={onQuickEdit} />
    </div>
  );
}

function TransportTab({ itinerary, runId, onUpdated, isUpdating = false, pendingSections = [], isOffline = false, onQuickEdit }: { itinerary: Itinerary; runId?: string | null; onUpdated?: (raw: unknown, runId: string) => void; isUpdating?: boolean; pendingSections?: string[]; isOffline?: boolean; onQuickEdit?: (prompt: string) => void }) {
  return (
    <div className="inspector-content">
      <div className="tab-intro"><h2>交通路线与费用</h2><p>交通费用按路线步骤相加；单程、人数与席别以来源说明为准，购买前请复核报价。</p></div>
      <div className="transport-list">
        {itinerary.transport.map((leg, index) => {
          const isPending = isUpdating && legPending(leg, index, itinerary.transport.length, pendingSections);
          return (
          <div className={`transport-leg ${isPending ? "is-pending" : ""}`} key={`${leg.from}-${leg.to}-${index}`}>
            <div className="transport-index">{String(index + 1).padStart(2, "0")}</div>
            <div className="transport-route"><strong>{leg.from}</strong><span className="route-line" /><strong>{leg.to}</strong>{isPending && <span className="pending-tag">重新查询中</span>}</div>
            <div className="transport-detail"><span className="transport-mode"><TrainFront size={14} /> {leg.mode}</span><span>{leg.duration}</span><strong className="transport-fare">{leg.cost !== undefined ? `参考 ${formatCurrency(leg.cost)}` : leg.knownCost !== undefined ? `已知 ${formatCurrency(leg.knownCost)} · 其余待确认` : "费用待确认"}</strong></div>
            <p>{leg.detail}</p>
            {leg.status === "self_arranged" && <p>可用窗口：{leg.availableWindow ?? "待确认"}{leg.arrivalDeadline ? ` · 到站截止：${leg.arrivalDeadline}` : ""}。这是预留安排，路线与耗时由你确认。{leg.recommendedMode ? `可考虑${leg.recommendedMode}（方式建议未核验）。` : ""}</p>}
            <SourceBadge kind={leg.source.kind} label={leg.status === "self_arranged" ? "自行衔接 · 路线未核验" : leg.source.label} />
            {Boolean(leg.alternatives?.length) && <section className="transport-alternatives" aria-label="备选路线方案"><strong>备选方案（按所示起终点选择）</strong>{leg.alternatives?.map((option, optionIndex) => <div className="transport-alternative" key={`${option.routeName ?? option.mode}-${optionIndex}`}><div className="transport-route"><strong>{option.routeName ?? option.mode}</strong><span className="route-line" /><span>{option.from} → {option.to}</span></div><div className="transport-detail"><span>{option.mode}</span>{option.duration && <span>{option.duration}</span>}{option.cost !== undefined && <span>参考 {formatCurrency(option.cost)}</span>}</div>{option.instruction && <p>{option.instruction}</p>}<SourceBadge kind={option.source.kind} label={option.source.label} /></div>)}</section>}
            {leg.navigationUrl && <a className="navigation-link" href={leg.navigationUrl} target="_blank" rel="noopener noreferrer">在高德中查询本段交通 ↗</a>}
            {!leg.fareSources?.length && leg.source.detail && <small className="fare-source-detail">{leg.source.detail}</small>}
            {Boolean(leg.fareSources?.length) && (
              <ExpandableCard title="查看费用来源" subtitle={`${leg.fareSources?.length ?? 0} 条报价来源`} className="fare-evidence">
                {leg.fareSources?.map((source, sourceIndex) => <p key={sourceIndex}>{source.label} · {source.detail}</p>)}
              </ExpandableCard>
            )}
          </div>
          );
        })}
        {itinerary.manualTransfers?.map(leg => <section className="transport-leg" key={leg.id} aria-label="待自行安排的接驳">
          <div className="transport-route"><strong>{leg.from}</strong><span className="route-line" /><strong>{leg.to}</strong></div>
          <p>{leg.date} · 自行安排 · 路线未核验</p>
          <p>推荐方式：{leg.recommendedMode}（建议，出发前核对）。{leg.arrivalDeadline ? `须在 ${leg.arrivalDeadline} 前到达，仍需确认能否赶上。` : "到达时限待确认。"}</p>
          <p>{leg.message}</p>
        </section>)}
      </div>
      {itinerary.transport.length === 0 && !itinerary.manualTransfers?.length && <p className="transport-empty">尚未取得交通路线与报价，可在对话中补充出发地、目的地和日期。</p>}
      {itinerary.transportCoverage?.some(leg => leg.status !== "not_required" && ["local", "arrival", "departure"].includes(leg.kind ?? "")) && <section className="route-query-list" aria-label="按路段补查">
        <h3>按路段补查</h3><p>选择一段交通查询路线与耗时，行程时间和其他安排保留。查询后请核对实际接驳与班次是否衔接。</p>
        {itinerary.transportCoverage.filter(leg => leg.status !== "not_required" && ["local", "arrival", "departure"].includes(leg.kind ?? "")).map(leg => <RouteQuery key={`${runId}-${leg.id}`} leg={leg} date={leg.date ?? itinerary.days[leg.dayIndex]?.date} runId={runId} onUpdated={onUpdated} />)}
      </section>}
      <DomesticInsightsPanel mode="transport" runId={runId} isOffline={isOffline} onQuickEdit={onQuickEdit} />
    </div>
  );
}

const isEditableDayItem = (item: Itinerary["days"][number]["items"][number]) =>
  !item.fixedTime &&
  !["rail", "train", "transport", "flight", "stay", "lodging", "hotel"].includes(
    (item.kind ?? "").toLowerCase(),
  );

function parseClockMin(raw?: string): number | null {
  if (!raw) return null;
  const match = /^(\d{1,2}):(\d{2})$/.exec(raw.trim());
  if (!match) return null;
  return Number(match[1]) * 60 + Number(match[2]);
}

function periodBandClass(start?: string): string {
  const m = parseClockMin(start);
  if (m === null) return "is-daytime";
  if (m < 12 * 60) return "is-morning";
  if (m < 17 * 60 + 30) return "is-afternoon";
  return "is-evening";
}

function DaysTab({
  itinerary,
  runId,
  onUpdated,
  onQuickEdit,
  onReplanFromNow,
  onAddToWishlist,
  onInlineUpdate,
  initialPortable = false,
  onPortableChange,
  isOffline = false,
  isUpdating = false,
  wishlist = [],
}: {
  itinerary: Itinerary;
  runId?: string | null;
  onUpdated?: (raw: unknown, runId: string) => void;
  onQuickEdit?: (prompt: string) => void;
  onReplanFromNow?: (input: { dayIndex: number; currentTime?: string; skipTitles?: string[]; reason?: string }) => void;
  onAddToWishlist?: (input: AddWishlistInput) => void;
  onInlineUpdate?: InlineItineraryUpdater;
  initialPortable?: boolean;
  onPortableChange?: (next: boolean) => void;
  isOffline?: boolean;
  isUpdating?: boolean;
  wishlist?: WishlistItem[];
}) {
  const now = new Date();
  const todayIso = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
  const defaultClock = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
  const matchedToday = itinerary.days.findIndex((day) => day.date === todayIso);
  const [todayMode, setTodayMode] = useState(() => Boolean(initialPortable));
  const [selectedDay, setSelectedDay] = useState(() => (matchedToday >= 0 ? matchedToday : 0));
  const [dragHoverDay, setDragHoverDay] = useState<number | null>(null);
  const [dragHoverItem, setDragHoverItem] = useState<{ dayIndex: number; itemIndex: number; pos: "before" | "after" } | null>(null);
  const [replanDay, setReplanDay] = useState<number | null>(null);
  const [replanClock, setReplanClock] = useState(defaultClock);
  const [replanReason, setReplanReason] = useState("");
  const [replanSkip, setReplanSkip] = useState<string[]>([]);
  const [nearbyItemIdx, setNearbyItemIdx] = useState<number | null>(null);
  const [wayfindingTarget, setWayfindingTarget] = useState<{
    item: Itinerary["days"][number]["items"][number];
    dayLabel: string;
  } | null>(null);
  const [collapsedDays, setCollapsedDays] = useState<Record<number, boolean>>({});

  useEffect(() => {
    setTodayMode(Boolean(initialPortable));
  }, [initialPortable]);

  const setPortable = (next: boolean) => {
    setTodayMode(next);
    onPortableChange?.(next);
  };

  const activeDayIndex = Math.min(selectedDay, Math.max(0, itinerary.days.length - 1));
  const activeDay = itinerary.days[activeDayIndex];
  const dayTransport = itinerary.transport.filter((leg) => leg.dayIndex === activeDayIndex);
  const nowMinutes = now.getHours() * 60 + now.getMinutes();
  const activeItem = activeDay?.items.find((it) => {
    const s = parseClockMin(it.start);
    const e = parseClockMin(it.end);
    return s !== null && e !== null && s <= nowMinutes && nowMinutes < e;
  });
  const upcomingItem = activeDay?.items.find((it) => {
    const s = parseClockMin(it.start);
    return s !== null && s > nowMinutes;
  });
  const upcomingMinutes = upcomingItem ? (parseClockMin(upcomingItem.start) ?? nowMinutes) - nowMinutes : null;

  const toggleReplan = (dayIdx: number) => {
    const now = new Date();
    setReplanClock(`${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`);
    setReplanDay((cur) => (cur === dayIdx ? null : dayIdx));
    setReplanReason("");
    setReplanSkip([]);
  };

  const renderReplanBox = (dayIdx: number) => {
    if (replanDay !== dayIdx || !onReplanFromNow) return null;
    const targetDay = itinerary.days[dayIdx];
    const flexItems = (targetDay?.items ?? []).filter(isEditableDayItem);
    return (
      <div className="emergency-replan-box" role="region" aria-label={`第 ${dayIdx + 1} 天应急重排`}>
        <div className="emergency-replan-row">
          <label>
            当前时刻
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
            placeholder="延误原因（如：下雨堵车、刚落地）"
            onChange={(e) => setReplanReason(e.target.value)}
          />
        </div>
        {flexItems.length > 0 && (
          <div className="emergency-replan-skips">
            <span>可选跳过：</span>
            {flexItems.map((it, skipIdx) => {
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
                dayIndex: dayIdx,
                currentTime: replanClock,
                skipTitles: [...new Set(replanSkip.map((entry) => entry.replace(/^\d+:/, "")))],
                reason: replanReason.trim() || undefined,
              });
              setReplanDay(null);
            }}
          >
            确认从 {replanClock || "现在"} 重排第 {dayIdx + 1} 天
          </button>
          <button type="button" className="emergency-replan-cancel" onClick={() => setReplanDay(null)}>
            取消
          </button>
        </div>
      </div>
    );
  };

  return (
    <div className="inspector-content">
      <div className="tab-intro"><h2>逐日安排</h2><p>普通活动按建议时段和大致时长安排，路上耽搁可顺延或缩减游览；真实班次、预约和到站截止请保留。</p></div>
      <SegmentedControl
        className="days-mode-switch"
        ariaLabel="日程视图切换"
        value={todayMode ? "portable" : "all"}
        onChange={(next) => setPortable(next === "portable")}
        options={[
          { id: "all", label: "全部日程" },
          { id: "portable", label: "便携单日模式" },
        ]}
      />
      {todayMode && activeDay ? (
        <div className="portable-today-view">
          <div className="portable-day-tabs" role="tablist" aria-label="选择便携查看日期">
            {itinerary.days.map((day, index) => (
              <button
                key={`${day.date}-${index}`}
                type="button"
                role="tab"
                aria-selected={index === activeDayIndex}
                className={index === activeDayIndex ? "active" : ""}
                onClick={() => {
                  setSelectedDay(index);
                  setNearbyItemIdx(null);
                }}
              >
                第 {index + 1} 天{day.date === todayIso ? "（今天）" : ""}
              </button>
            ))}
          </div>
          {(activeItem || upcomingItem) && (
            <div className="portable-focus-strip" role="status">
              <span className="portable-focus-dot" />
              {activeItem ? (
                <span>
                  正在进行：<strong>{activeItem.title}</strong>
                  {activeItem.end ? `（预计 ${activeItem.end} 结束）` : ""}
                </span>
              ) : (
                <span>
                  下一站{upcomingMinutes !== null && upcomingMinutes <= 180 ? `（约 ${upcomingMinutes} 分钟后）` : ""}：
                  <strong>{upcomingItem?.title}</strong>
                  {upcomingItem?.start ? ` · ${upcomingItem.start}` : ""}
                </span>
              )}
            </div>
          )}
          <div className={`portable-day-banner ${isRainyDay(activeDay) ? "is-rainy" : ""}`}>
            <div>
              <strong>第 {activeDayIndex + 1} 天 · {activeDay.date}</strong>
              <span>{activeDay.weather} · {activeDay.temperature}</span>
            </div>
            <div className="portable-banner-actions">
              {onReplanFromNow && (
                <button
                  type="button"
                  className="quick-edit-chip is-emergency"
                  disabled={isUpdating}
                  onClick={() => toggleReplan(activeDayIndex)}
                >
                  <Clock size={12} />
                  从现在开始重排
                </button>
              )}
              {onQuickEdit && isRainyDay(activeDay) && (
                <button
                  type="button"
                  className="quick-edit-chip is-rainy"
                  disabled={isUpdating}
                  onClick={() => onQuickEdit(rainyPlanBPrompt(activeDay, activeDayIndex))}
                >
                  雨天室内 Plan B
                </button>
              )}
            </div>
          </div>
          {renderReplanBox(activeDayIndex)}
          <div className="portable-cards">
            {activeDay.items.map((item, idx) => {
              const nextItem = activeDay.items[idx + 1];
              const matchedLeg = nextItem
                ? dayTransport.find(
                    (leg) =>
                      (leg.from && item.title.includes(leg.from)) ||
                      (leg.to && nextItem.title.includes(leg.to)),
                  )
                : undefined;
              const straightMeters =
                nextItem && isValidGeo(item.geo) && isValidGeo(nextItem.geo)
                  ? haversineMeters(item.geo, nextItem.geo)
                  : null;
              return (
                <div key={`${activeDay.date}-${item.title}-${idx}`} className="portable-step-wrap">
                  <article className={`portable-card ${periodBandClass(item.start)}`}>
                    <div className="portable-card-head">
                      <span className="portable-time">{item.start ?? "全天"}{item.end ? ` – ${item.end}` : ""}</span>
                      <strong>{item.title}</strong>
                    </div>
                    {item.location && <p className="portable-loc"><MapPin size={13} /> {item.location}</p>}
                    <p className="portable-desc">{item.description}</p>
                    <div className="portable-card-actions">
                      <button
                        type="button"
                        className="portable-action-btn"
                        onClick={() =>
                          setWayfindingTarget({
                            item,
                            dayLabel: `第 ${activeDayIndex + 1} 天 · ${activeDay.date}`,
                          })
                        }
                      >
                        <Signpost size={13} />
                        大字问路
                      </button>
                      <button
                        type="button"
                        className="portable-action-btn"
                        onClick={() => setNearbyItemIdx((cur) => (cur === idx ? null : idx))}
                      >
                        <Compass size={13} />
                        搜附近 1km
                      </button>
                      {item.navigationUrl && (
                        <a className="portable-nav-btn" href={item.navigationUrl} target="_blank" rel="noopener noreferrer">
                          高德导航 ↗
                        </a>
                      )}
                    </div>
                    {nearbyItemIdx === idx && (
                      <NearbyDrawer
                        anchorTitle={item.title}
                        anchorGeo={item.geo}
                        destination={itinerary.destination}
                        dayIndex={activeDayIndex}
                        isOffline={isOffline}
                        onInsertAfter={
                          onQuickEdit
                            ? (poi, dayIdx, afterTitle) =>
                                onQuickEdit(`@本地模型 在第${dayIdx + 1}天「${afterTitle}」后加上「${poi.name}」`)
                            : undefined
                        }
                        onAddToWishlist={onAddToWishlist}
                        onAskRednote={onQuickEdit}
                        onClose={() => setNearbyItemIdx(null)}
                      />
                    )}
                  </article>
                  {nextItem && (matchedLeg || straightMeters !== null) && (
                    <div className="portable-leg-bridge">
                      <span className="portable-bridge-line" />
                      <span className="portable-bridge-pill">
                        {matchedLeg
                          ? `${matchedLeg.mode}${matchedLeg.duration ? ` · ${matchedLeg.duration}` : ""}`
                          : `距下一站直线约 ${formatDistanceMeters(straightMeters ?? 0)}`}
                      </span>
                      {matchedLeg?.navigationUrl && (
                        <a href={matchedLeg.navigationUrl} target="_blank" rel="noopener noreferrer">
                          路线 ↗
                        </a>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          {dayTransport.length > 0 && (
            <section className="portable-transport" aria-label="当日交通接驳">
              <h4>当日交通与接驳</h4>
              <ul>
                {dayTransport.map((leg, idx) => (
                  <li key={`${leg.from}-${leg.to}-${idx}`}>
                    <div>
                      <strong>{leg.from} → {leg.to}</strong>
                      <span>{leg.mode}{leg.duration ? ` · ${leg.duration}` : ""}</span>
                      {leg.detail && <small>{leg.detail}</small>}
                    </div>
                    {leg.navigationUrl && (
                      <a className="portable-nav-btn" href={leg.navigationUrl} target="_blank" rel="noopener noreferrer">
                        路线 ↗
                      </a>
                    )}
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>
      ) : (
        <>
          <nav className="day-jump-list" aria-label="选择行程日期">{itinerary.days.map((day, index) => <a key={`${day.date}-${index}`} href={`#trip-day-${index}`}>第 {index + 1} 天<span>{day.date}</span></a>)}</nav>
          {wishlist.length > 0 && (
            <section className="days-wishlist-strip" aria-label="候选池快捷排程">
              <div className="days-wishlist-head">
                <strong><Bookmark size={14} /> 候选池（{wishlist.length} 项）</strong>
                <span>拖拽到下方某一天即可直接排入行程</span>
              </div>
              <div className="days-wishlist-chips">
                {wishlist.map((wl) => (
                  <div
                    key={wl.id}
                    className="days-wishlist-chip"
                    draggable={Boolean(onQuickEdit && !isUpdating)}
                    data-wishlist-id={wl.id}
                    onDragStart={(event) => startNativeDrag(event, { kind: "wishlist-item", item: wl })}
                    onDragEnd={() => setActiveDrag(null)}
                  >
                    <GripVertical size={12} aria-hidden="true" />
                    <span>{wl.name}</span>
                    {onQuickEdit && (
                      <button
                        type="button"
                        disabled={isUpdating}
                        onClick={() => onQuickEdit(buildWishlistAddPrompt(wl, 0))}
                        title="快速排入第 1 天"
                      >
                        +第1天
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </section>
          )}
          <div className="days-list">
            {itinerary.days.map((day, dayIndex) => (
              <section
                id={`trip-day-${dayIndex}`}
                className={`day-block ${dragHoverDay === dayIndex ? "is-drop-target" : ""}`}
                key={`${day.date}-${dayIndex}`}
                data-drop-day={dayIndex}
                onDragOver={(event) => {
                  if (!onQuickEdit || isUpdating) return;
                  const active = getActiveDrag();
                  if (!active && !event.dataTransfer?.types?.length) return;
                  event.preventDefault();
                  setDragHoverDay(dayIndex);
                }}
                onDragLeave={() => setDragHoverDay((cur) => (cur === dayIndex ? null : cur))}
                onDrop={(event) => {
                  setDragHoverDay(null);
                  setDragHoverItem(null);
                  if (!onQuickEdit || isUpdating) return;
                  const payload = readDroppedDrag(event);
                  setActiveDrag(null);
                  if (!payload) return;
                  event.preventDefault();
                  if (payload.kind === "wishlist-item") {
                    onQuickEdit(buildWishlistAddPrompt(payload.item, dayIndex));
                    pushToast({ title: `已将「${payload.item.name}」排入第 ${dayIndex + 1} 天`, tone: "success" });
                  } else if (payload.kind === "itinerary-item" && payload.dayIndex !== dayIndex) {
                    onQuickEdit(buildCrossDayMovePrompt(payload.dayIndex, payload.title, dayIndex));
                    pushToast({ title: `已将「${payload.title}」移至第 ${dayIndex + 1} 天`, tone: "info" });
                  }
                }}
              >
                <div className="day-heading"><div><span className="day-date">{day.date}</span><h3>{day.label}</h3></div><div className="day-heading-actions"><button type="button" className="day-card-collapse-btn" aria-expanded={!collapsedDays[dayIndex]} onClick={() => setCollapsedDays((prev) => ({ ...prev, [dayIndex]: !prev[dayIndex] }))}><ChevronDown size={12} /><span>{collapsedDays[dayIndex] ? `展开 ${day.items.length} 项` : "收起"}</span></button>{onReplanFromNow && <button type="button" className="quick-edit-chip is-emergency" disabled={isUpdating} onClick={() => toggleReplan(dayIndex)}><Clock size={12} /> 从现在重排</button>}{onQuickEdit && <><button type="button" className="quick-edit-chip" disabled={isUpdating} onClick={() => onQuickEdit(`@本地模型 第${dayIndex + 1}天顺路重排`)}>顺路重排</button>{isRainyDay(day) && <button type="button" className="quick-edit-chip is-rainy" disabled={isUpdating} onClick={() => onQuickEdit(rainyPlanBPrompt(day, dayIndex))}>雨天室内 Plan B</button>}{dayIndex + 1 < itinerary.days.length && <button type="button" className="quick-edit-chip" disabled={isUpdating} onClick={() => onQuickEdit(`@本地模型 第${dayIndex + 1}天和第${dayIndex + 2}天互换`)}>与第{dayIndex + 2}天互换</button>}</>}<WeatherQuery itinerary={itinerary} dayIndex={dayIndex} runId={runId} onUpdated={onUpdated} /></div></div>
                {renderReplanBox(dayIndex)}
                <div className={`expandable-card-body ${!collapsedDays[dayIndex] ? "is-open" : ""}`} aria-hidden={Boolean(collapsedDays[dayIndex])}>
                  <div className="expandable-card-inner">
                    <div className="day-items">
                  {day.items.map((item, itemIdx) => {
                    const canDrag = Boolean(onQuickEdit && !isUpdating && isEditableDayItem(item));
                    const dropMark =
                      dragHoverItem && dragHoverItem.dayIndex === dayIndex && dragHoverItem.itemIndex === itemIdx
                        ? `is-drop-${dragHoverItem.pos}`
                        : "";
                    return (
                    <div
                      className={`day-item ${canDrag ? "is-draggable" : ""} ${dropMark}`.trim()}
                      key={`${day.date}-${itemIdx}-${item.title}`}
                      draggable={canDrag}
                      data-draggable-item={canDrag ? item.title : undefined}
                      data-day-index={dayIndex}
                      onDragStart={(event) => {
                        if (!canDrag) return;
                        startNativeDrag(event, {
                          kind: "itinerary-item",
                          dayIndex,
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
                        if (active.dayIndex === dayIndex && active.itemIndex === itemIdx) return;
                        event.preventDefault();
                        if (active.dayIndex === dayIndex) {
                          const rect = event.currentTarget.getBoundingClientRect();
                          const pos = event.clientY < rect.top + rect.height / 2 ? "before" : "after";
                          setDragHoverItem({ dayIndex, itemIndex: itemIdx, pos });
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
                        if (payload.dayIndex === dayIndex && payload.itemIndex !== itemIdx) {
                          event.preventDefault();
                          event.stopPropagation();
                          const pos =
                            hoverSnapshot && hoverSnapshot.dayIndex === dayIndex && hoverSnapshot.itemIndex === itemIdx
                              ? hoverSnapshot.pos
                              : payload.itemIndex > itemIdx
                                ? "before"
                                : "after";
                          onQuickEdit(buildReorderPrompt(dayIndex, payload.title, item.title, pos));
                          pushToast({ title: "已提交日程排序调整", description: payload.title, tone: "info" });
                        }
                      }}
                    >
                      <ContextMenu
                        ariaLabel={`${item.title} 快捷菜单`}
                        actions={[
                          ...(onQuickEdit && isEditableDayItem(item) && !isUpdating
                            ? [
                                {
                                  id: "plus-30",
                                  label: "延长 30 分钟",
                                  icon: <Clock size={13} />,
                                  onSelect: () => onQuickEdit(`@本地模型 ${item.title}延长30分钟`),
                                },
                                {
                                  id: "minus-30",
                                  label: "缩短 30 分钟",
                                  icon: <Clock size={13} />,
                                  onSelect: () => onQuickEdit(`@本地模型 ${item.title}缩短30分钟`),
                                },
                              ]
                            : []),
                          {
                            id: "wayfinding",
                            label: "大字问路卡",
                            icon: <Signpost size={13} />,
                            onSelect: () =>
                              setWayfindingTarget({
                                item,
                                dayLabel: `第 ${dayIndex + 1} 天 · ${itinerary.days[dayIndex]?.date ?? ""}`,
                              }),
                          },
                          {
                            id: "nearby",
                            label: "搜附近 1km",
                            icon: <Compass size={13} />,
                            onSelect: () => {
                              setSelectedDay(dayIndex);
                              setPortable(true);
                              setNearbyItemIdx(itemIdx);
                            },
                          },
                          ...(onReplanFromNow
                            ? [
                                {
                                  id: "replan-day",
                                  label: "从现在重排本日",
                                  icon: <Clock size={13} />,
                                  onSelect: () => {
                                    const now = new Date();
                                    setReplanClock(`${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`);
                                    setReplanReason("");
                                    setReplanSkip([]);
                                    setReplanDay(dayIndex);
                                  },
                                },
                              ]
                            : []),
                          ...(onQuickEdit && isEditableDayItem(item) && !isUpdating
                            ? [
                                {
                                  id: "remove-item",
                                  label: "移除此项",
                                  danger: true,
                                  dividerBefore: true,
                                  icon: <X size={13} />,
                                  onSelect: () => onQuickEdit(`@本地模型 去掉${item.title}`),
                                },
                              ]
                            : []),
                        ]}
                      >
                        <div className="day-item-time">{item.start}<br /><span>{item.end}</span></div>
                        <div className="day-item-content">
                          <div className="day-item-title-row">
                            {canDrag && <span className="drag-handle" aria-hidden="true" title="拖拽调整顺序或移至其他天"><GripVertical size={13} /></span>}
                            <strong>{item.title}</strong>
                          </div>
                          {item.location ? <span className="item-location"><MapPin size={12} /> {item.location}</span> : null}
                          <p>
                            <InlineEditable
                              value={item.description}
                              multiline
                              ariaLabel={`编辑 ${item.title} 备注`}
                              disabled={!onInlineUpdate}
                              onCommit={(nextDesc) => {
                                onInlineUpdate?.(
                                  (current) => ({
                                    ...current,
                                    days: current.days.map((d, dIdx) =>
                                      dIdx === dayIndex
                                        ? {
                                            ...d,
                                            items: d.items.map((it, iIdx) =>
                                              iIdx === itemIdx ? { ...it, description: nextDesc } : it,
                                            ),
                                          }
                                        : d,
                                    ),
                                  }),
                                  { item_updates: [{ day_index: dayIndex, item_index: itemIdx, tips: nextDesc }] },
                                );
                              }}
                            />
                          </p>
                          <div className="item-meta-actions"><SourceBadge kind={item.source.kind} label={item.source.label} />{item.navigationUrl && <a className="navigation-link" href={item.navigationUrl} target="_blank" rel="noopener noreferrer">在高德中查看地点 ↗</a>}{onQuickEdit && isEditableDayItem(item) && <div className="item-quick-actions"><button type="button" className="item-quick-btn" disabled={isUpdating} onClick={() => onQuickEdit(`@本地模型 ${item.title}延长30分钟`)}>+30分</button><button type="button" className="item-quick-btn" disabled={isUpdating} onClick={() => onQuickEdit(`@本地模型 ${item.title}缩短30分钟`)}>-30分</button><button type="button" className="item-quick-btn is-danger" disabled={isUpdating} onClick={() => onQuickEdit(`@本地模型 去掉${item.title}`)}>移除</button></div>}</div>
                        </div>
                      </ContextMenu>
                    </div>
                    );
                  })}
                    </div>
                  </div>
                </div>
              </section>
            ))}
          </div>
        </>
      )}
      <WayfindingCardDialog
        open={wayfindingTarget !== null}
        item={wayfindingTarget?.item ?? null}
        destination={itinerary.destination}
        dayLabel={wayfindingTarget?.dayLabel ?? ""}
        onClose={() => setWayfindingTarget(null)}
      />
    </div>
  );
}

function CurrencyConverterCard({
  destination,
  estimatedCost,
  isOffline = false,
}: {
  destination: string;
  estimatedCost: number | null;
  isOffline?: boolean;
}) {
  const detected = detectCurrencyForDestination(destination);
  const initialCurrency = detected ?? REFERENCE_CURRENCIES[0];
  const [currencyCode, setCurrencyCode] = useState(initialCurrency.code);
  const selected = REFERENCE_CURRENCIES.find((item) => item.code === currencyCode) ?? initialCurrency;
  const selectedCodeRef = useRef(selected.code);
  selectedCodeRef.current = selected.code;
  const [rateInput, setRateInput] = useState(String(initialCurrency.refCnyPerBase));
  const [referenceRates, setReferenceRates] = useState<FxRatesResponse["rates"]>({});
  const [refreshingFx, setRefreshingFx] = useState(false);
  const fxRequestIdRef = useRef(0);
  const initialCny = estimatedCost !== null && estimatedCost > 0 ? estimatedCost : 1000;
  const [cnyInput, setCnyInput] = useState(String(Math.round(initialCny)));
  const cnyInputRef = useRef(cnyInput);
  cnyInputRef.current = cnyInput;
  const [foreignInput, setForeignInput] = useState(() => {
    const converted = convertCnyToForeign(initialCny, initialCurrency, initialCurrency.refCnyPerBase);
    return initialCurrency.unitBase === 100 ? String(Math.round(converted)) : converted.toFixed(2);
  });

  const parsedRate = Number(rateInput);
  const defaultRateFor = (currency = selected) =>
    referenceRates[currency.code]?.cny_per_base ?? currency.refCnyPerBase;
  const activeRate = Number.isFinite(parsedRate) && parsedRate > 0 ? parsedRate : defaultRateFor(selected);
  const reference = referenceRates[selected.code];
  const isLiveReference = reference?.source === "live_reference";
  const referenceUpdatedAt = reference?.updated_at ? Date.parse(reference.updated_at) : NaN;

  const loadFxRates = async (refresh = false) => {
    if (isOffline) return;
    const requestId = ++fxRequestIdRef.current;
    setRefreshingFx(true);
    try {
      const payload = await api.getFxRates(refresh);
      if (requestId !== fxRequestIdRef.current) return;
      if (payload?.rates && typeof payload.rates === "object") {
        const nextRates: FxRatesResponse["rates"] = {};
        for (const [code, entry] of Object.entries(payload.rates)) {
          if (entry && Number.isFinite(entry.cny_per_base) && entry.cny_per_base > 0) {
            nextRates[code] = entry;
          }
        }
        setReferenceRates(nextRates);
        const currentCurrency =
          REFERENCE_CURRENCIES.find((item) => item.code === selectedCodeRef.current) ?? selected;
        const updatedRate = nextRates[currentCurrency.code]?.cny_per_base;
        if (typeof updatedRate === "number" && updatedRate > 0) {
          setRateInput(String(updatedRate));
          syncFromCny(cnyInputRef.current || "1000", currentCurrency, updatedRate);
        }
      }
    } catch {
      /* Offline or mock environments stay on static reference rates. */
    } finally {
      if (requestId === fxRequestIdRef.current) {
        setRefreshingFx(false);
      }
    }
  };

  const syncFromCny = (rawCny: string, currency = selected, rate = activeRate) => {
    setCnyInput(rawCny);
    const num = Number(rawCny);
    if (!rawCny.trim() || !Number.isFinite(num) || num < 0) {
      setForeignInput("");
      return;
    }
    const converted = convertCnyToForeign(num, currency, rate);
    setForeignInput(currency.unitBase === 100 && converted >= 100 ? String(Math.round(converted)) : converted.toFixed(2));
  };

  const syncFromForeign = (rawForeign: string, currency = selected, rate = activeRate) => {
    setForeignInput(rawForeign);
    const num = Number(rawForeign);
    if (!rawForeign.trim() || !Number.isFinite(num) || num < 0) {
      setCnyInput("");
      return;
    }
    const converted = convertForeignToCny(num, currency, rate);
    setCnyInput(converted.toFixed(2));
  };

  const content = (
    <div className="currency-converter-body">
      <div className="currency-converter-row">
        <label>
          <span>目的地币种</span>
          <select
            aria-label="选择换算币种"
            value={selected.code}
            onChange={(event) => {
              const next = REFERENCE_CURRENCIES.find((item) => item.code === event.target.value) ?? selected;
              const nextRate = defaultRateFor(next);
              setCurrencyCode(next.code);
              setRateInput(String(nextRate));
              syncFromCny(cnyInput || "1000", next, nextRate);
            }}
          >
            {REFERENCE_CURRENCIES.map((item) => (
              <option key={item.code} value={item.code}>
                {item.name}（{item.code}）
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>参考汇率（{selected.unitBase} {selected.code} ≈ CNY）</span>
          <input
            type="number"
            min="0.0001"
            step="any"
            aria-label="参考汇率"
            value={rateInput}
            onChange={(event) => {
              const nextRaw = event.target.value;
              setRateInput(nextRaw);
              const nextRate = Number(nextRaw);
              if (Number.isFinite(nextRate) && nextRate > 0) {
                syncFromCny(cnyInput, selected, nextRate);
              }
            }}
          />
        </label>
      </div>
      <div className="currency-converter-row">
        <label>
          <span>人民币（CNY）</span>
          <input
            type="number"
            min="0"
            step="any"
            aria-label="人民币金额"
            value={cnyInput}
            onChange={(event) => syncFromCny(event.target.value)}
          />
        </label>
        <label>
          <span>{selected.name}（{selected.code}）</span>
          <input
            type="number"
            min="0"
            step="any"
            aria-label="外币金额"
            value={foreignInput}
            onChange={(event) => syncFromForeign(event.target.value)}
          />
        </label>
      </div>
      <div className="currency-converter-foot">
        <div className="dock-day-actions">
          {estimatedCost !== null && estimatedCost > 0 && (
            <button
              type="button"
              className="quick-edit-chip"
              onClick={() => syncFromCny(String(Math.round(estimatedCost)))}
            >
              按参考总额换算（≈ {formatForeignAmount(convertCnyToForeign(estimatedCost, selected, activeRate), selected)}）
            </button>
          )}
          <button
            type="button"
            className="quick-edit-chip"
            disabled={refreshingFx || isOffline}
            title={isOffline ? "离线模式下暂不支持更新参考牌价" : undefined}
            onClick={() => void loadFxRates(true)}
          >
            {refreshingFx ? "同步中…" : "更新参考牌价"}
          </button>
        </div>
        <small>
          {isLiveReference ? "联网参考汇率" : "静态参考汇率"}
          {isLiveReference && Number.isFinite(referenceUpdatedAt)
            ? `，采集于 ${new Date(referenceUpdatedAt).toLocaleString("zh-CN")}`
            : ""}
          ，仅作预算换算，实际支付以银行或卡组织实时牌价为准。
        </small>
      </div>
    </div>
  );

  if (detected) {
    return (
      <section className="currency-converter-card" aria-label="参考汇率换算器">
        <div className="currency-converter-head">
          <strong>境外参考汇率换算 · {selected.name}（{selected.code}）</strong>
          <span>{selected.unitBase} {selected.code} ≈ ¥{activeRate}</span>
        </div>
        {content}
      </section>
    );
  }

  return (
    <ExpandableCard className="currency-converter-card is-collapsible" title="参考汇率换算工具" subtitle="支持出境币种换算">
      {content}
    </ExpandableCard>
  );
}

function BudgetTab({ itinerary, isOffline = false }: { itinerary: Itinerary; isOffline?: boolean }) {
  const pendingRailBudget = itinerary.unconfirmed.find(note => note.startsWith("铁路预算待确认："));
  const hasLodging = itinerary.budgetBreakdown.some((item) => /住宿|酒店|民宿/.test(item.label));
  const categories = itinerary.budgetBreakdown.map((item, index) => ({
    ...item, color: ["blue", "orange", "coral", "purple"][index % 4],
  }));
  const remaining = itinerary.budget !== null && itinerary.estimatedCost !== null
    ? itinerary.budget - itinerary.estimatedCost : null;
  const isOverBudget = remaining !== null && remaining < 0;
  const budgetLimit = Math.max(itinerary.budget ?? 0, itinerary.estimatedCost ?? 0, 1);
  const unpriced = categories.filter(row => row.value === null).length;
  const sourcePending = categories.filter(row => row.provenanceStatus === "unknown" || !row.provenanceStatus
    || row.provenanceStatus === "planning_estimate" && (!row.calculation || !row.basis) && !row.sources?.length).length;
  const verified = categories.reduce((sum, row) => sum + (row.provenanceStatus === "verified" ? row.value ?? 0 : 0), 0);
  const estimated = categories.reduce((sum, row) => sum + (row.provenanceStatus === "planning_estimate" ? row.value ?? 0 : 0), 0);
  const provided = categories.reduce((sum, row) => sum + (row.provenanceStatus === "user_provided" ? row.value ?? 0 : 0), 0);
  return (
    <div className="inspector-content">
      <div className="tab-intro"><h2>预算分配</h2><p>{itinerary.travelers === null ? "同行人数待确认；请核对估算口径。" : `按 ${itinerary.travelers} 人估算。`}{hasLodging ? "住宿已计入结构化预算。" : "住宿未列入结构化预算项。"}</p></div>
      <div className="budget-total"><div><span>{unpriced ? "已知部分合计" : "参考总额"}</span><strong>{itinerary.estimatedCost === null ? "待估算" : <AnimatedCounter value={itinerary.estimatedCost} formatter={formatCurrency} />}</strong></div><span className="budget-limit">{itinerary.budget === null ? "未设预算上限" : `上限 ${formatCurrency(itinerary.budget)}`}</span></div>
      <p className="budget-coverage">已核验 {formatCurrency(verified)} · 规划估算 {formatCurrency(estimated)}{provided ? ` · 用户提供 ${formatCurrency(provided)}` : ""} · {sourcePending} 项来源待补充{unpriced ? ` · ${unpriced} 项尚未定价，未计入合计` : ""}</p>
      <AnimatedProgress className={`budget-bar ${isOverBudget ? "is-over" : ""}`} percent={Math.min(((itinerary.estimatedCost ?? 0) / budgetLimit) * 100, 100)} danger={isOverBudget} ariaLabel="预算使用占比" />
      <div className="budget-breakdown">{categories.length ? categories.map((category, index) => <section className="budget-line" key={category.id || `${category.label}-${index}`}>
        <div className="budget-row"><span><i className={`budget-dot dot-${category.color}`} />{category.label}</span><strong>{category.value === null ? "待确认" : formatCurrency(category.value)}</strong></div>
        <p className="budget-line-status">{category.provenanceStatus === "verified" ? "已核验报价" : category.provenanceStatus === "user_provided" ? "用户提供，非核验报价" : category.provenanceStatus === "planning_estimate" ? (category.calculation && (category.basis || category.sources?.length) ? "有依据的规划估算" : "规划估算，计算依据待补充") : "来源不足，待确认"}</p>
        {category.calculation && <p className="budget-formula">计算：{category.calculation}</p>}
        {category.basis && <p>依据：{category.basis}</p>}
        {category.appliesTo && <p>适用范围：{category.appliesTo}</p>}
        <ExpandableCard className="budget-source-detail" title="查看来源与限制">
          <p>{category.provenanceMessage || "来源与计算依据待补充。"}</p>
          {category.sources?.map((source, sourceIndex) => <div key={sourceIndex}><p>{source.label}</p>{source.fetchedAt && <p>查询时间：{source.fetchedAt}</p>}{source.url && <a href={source.url} target="_blank" rel="noopener noreferrer">查看原始来源 ↗</a>}</div>)}
        </ExpandableCard>
      </section>) : <p className="budget-empty">尚未提供分项估算。可以在对话中补充人数和预算，让助手继续细化。</p>}</div>
      {pendingRailBudget && <div className="budget-note"><TrainFront size={16} /><span>{pendingRailBudget}</span></div>}
      <div className={`budget-note ${isOverBudget ? "is-over" : ""}`}><WalletCards size={16} /><span>{remaining === null ? "参考估算与预算上限分别计算；未核验价格以实际预订为准。" : isOverBudget ? `已列费用超出 ${formatCurrency(Math.abs(remaining))}；逐项来源和估算口径见上方。` : `${unpriced ? "已列费用的预算余量" : "预算余量"} ${formatCurrency(remaining)}；未确认费用以实际查询为准。`}</span></div>
      <CurrencyConverterCard
        key={`${itinerary.destination}-${detectCurrencyForDestination(itinerary.destination)?.code ?? "domestic"}`}
        destination={itinerary.destination}
        estimatedCost={itinerary.estimatedCost}
        isOffline={isOffline}
      />
    </div>
  );
}

function SourcesTab({ itinerary }: { itinerary: Itinerary }) {
  const grouped = itinerary.sources.reduce<Record<SourceKind, typeof itinerary.sources>>((acc, source) => { acc[source.kind].push(source); return acc; }, { tool: [], memory: [], knowledge: [], inference: [] });
  return (
    <div className="inspector-content">
      <div className="tab-intro"><h2>来源与确认度</h2><p>每条事实都保留来源类型；未确认项不会伪装成工具结论。</p></div>
      {Boolean(itinerary.attractionRules?.length) && <section className="official-rules"><h3>景区官方规则</h3>{itinerary.attractionRules?.map((rule, index) => <article key={`${rule.name}-${index}`}><strong>{rule.name} · {rule.status === "current" ? "已核对常规规则" : "需重新核验"}</strong><p>{rule.note}</p><small>核对日期：{rule.checkedAt} · </small>{rule.sourceUrl && <a href={rule.sourceUrl} target="_blank" rel="noopener noreferrer">查看官方来源 ↗</a>}</article>)}</section>}
      {Boolean(itinerary.inspirationRefs?.length) && <section className="official-rules" aria-label="攻略灵感"><h3>攻略灵感</h3><p>攻略灵感，仅供参考</p>{itinerary.inspirationRefs?.map((reference) => <article key={reference.identity}><a href={reference.url} target="_blank" rel="noopener noreferrer">{reference.title} ↗</a></article>)}</section>}
      <div className="source-groups">{(Object.keys(grouped) as SourceKind[]).filter((kind) => grouped[kind].length > 0).map((kind) => <div className="source-group" key={kind}><div className="source-group-heading"><SourceBadge kind={kind} /><span>{grouped[kind].length} 条</span></div>{grouped[kind].map((source) => <div className="source-row" key={`${kind}-${source.label}`}><div><strong>{source.label}</strong><p>{source.detail}</p></div><span>{source.confidence ? `${Math.round(source.confidence * 100)}%` : "—"}</span></div>)}</div>)}</div>
      {Boolean(itinerary.advisories?.length) && <section className="official-rules" aria-label="行程提示">
        <h3>行程提示</h3>
        <ul>{itinerary.advisories?.map((note, index) => <li key={index}>{note}</li>)}</ul>
      </section>}
      <UnconfirmedList items={itinerary.unconfirmed} />
    </div>
  );
}

function UnconfirmedList({ items, compact = false }: { items: string[]; compact?: boolean }) {
  return <section className={`unconfirmed ${compact ? "unconfirmed-compact" : ""}`}><div className="unconfirmed-heading"><AlertTriangle size={15} /><strong>待确认 {items.length} 项</strong></div><ul>{items.slice(0, compact ? 3 : undefined).map((item) => <li key={item}>{item}</li>)}</ul>{compact && items.length > 3 ? <span className="more-unconfirmed">还有 {items.length - 3} 项</span> : null}</section>;
}

export function Inspector({ itinerary, tab, onTabChange, onClose, runId, runStatus, sessionId, onMapUpdated, isUpdating = false, pendingSections = [], onQuickEdit, onReplanFromNow, onAddToWishlist, onInlineUpdate, initialPortable = false, onPortableChange, initialMapEntryId = null, isOffline = false, wishlist = [] }: { itinerary: Itinerary | null; tab: InspectorTab; onTabChange: (tab: InspectorTab) => void; onClose: () => void; runId?: string | null; runStatus?: string; sessionId?: string | null; onMapUpdated?: (raw: unknown, runId: string) => void; isUpdating?: boolean; pendingSections?: string[]; onQuickEdit?: (prompt: string) => void; onReplanFromNow?: (input: { dayIndex: number; currentTime?: string; skipTitles?: string[]; reason?: string }) => void; onAddToWishlist?: (input: AddWishlistInput) => void; onInlineUpdate?: InlineItineraryUpdater; initialPortable?: boolean; onPortableChange?: (next: boolean) => void; initialMapEntryId?: string | null; isOffline?: boolean; wishlist?: WishlistItem[] }) {
  const switchTab = (nextTab: InspectorTab) => runViewTransition(() => onTabChange(nextTab));
  const isFailedDraft = isFailedRunStatus(runStatus);
  const tabs: { id: InspectorTab; label: string; icon: typeof Activity }[] = [
    { id: "overview", label: "总览", icon: PanelRight },
    { id: "map", label: "地图", icon: MapPin },
    { id: "transport", label: "交通", icon: TrainFront },
    { id: "days", label: "逐日", icon: CalendarDays },
    { id: "budget", label: "预算", icon: WalletCards },
    { id: "sources", label: "来源", icon: FileCheck2 },
    { id: "prepare", label: "准备", icon: ListChecks },
  ];
  const visibleTabs = isFailedDraft ? tabs.filter(item => item.id === "sources") : tabs;
  const activeTab: InspectorTab = isFailedDraft ? "sources" : tab;
  if (!itinerary) {
    return <aside className="inspector" aria-label="详细结果"><div className="inspector-header"><h2>行程详情</h2><button className="icon-button inspector-close" onClick={onClose} title="关闭行程详情" aria-label="关闭行程详情"><X size={18} /></button></div><div className="empty-inspector"><MapPin size={30} /><strong>你的行程将在这里展开</strong><p>先在对话中描述旅行想法。生成行程后，可以查看每天的安排、交通、预算和信息来源。</p></div></aside>;
  }
  return (
    <aside className="inspector" aria-label="行程详情">
      <div className="inspector-header"><div><h2>{isFailedDraft ? `${itinerary.destination} · 未通过校验草稿` : `${itinerary.destination}，你的旅行计划`}</h2><p className="workspace-trip-meta">{itinerary.dateRange} · {itinerary.days.length} 天{isFailedDraft ? "（草稿未交付）" : "安排"}{isUpdating && pendingSections.length ? ` · 重新查询中：${pendingSections.map(pendingSectionLabel).join("、")}` : ""}</p></div><button className="icon-button inspector-close" onClick={onClose} title="关闭行程详情" aria-label="关闭行程详情"><X size={18} /></button></div>
      {isFailedDraft && <div className="inspector-failed-banner" role="alert"><AlertTriangle size={16} /><span>本次规划未能通过一致性校验，以下仅展示待确认与来源核查记录，不作为可用行程或参考预算。</span></div>}
      <div className="inspector-tabs" role="tablist" aria-label="行程视图">{visibleTabs.map(({ id, label, icon: Icon }, index) => <button id={`${id}-tab`} className={activeTab === id ? "active" : ""} role="tab" aria-selected={activeTab === id} aria-controls="itinerary-panel" tabIndex={activeTab === id ? 0 : -1} key={id} onClick={() => switchTab(id)} onKeyDown={(event) => {
        let nextIndex: number | undefined;
        if (event.key === "ArrowRight") nextIndex = (index + 1) % visibleTabs.length;
        if (event.key === "ArrowLeft") nextIndex = (index + visibleTabs.length - 1) % visibleTabs.length;
        if (event.key === "Home") nextIndex = 0;
        if (event.key === "End") nextIndex = visibleTabs.length - 1;
        if (nextIndex === undefined) return;
        event.preventDefault();
        switchTab(visibleTabs[nextIndex].id);
        document.getElementById(`${visibleTabs[nextIndex].id}-tab`)?.focus();
      }}><Icon size={15} /><span>{label}</span></button>)}</div>
      <div id="itinerary-panel" className={`inspector-scroll ${activeTab === "map" ? "inspector-map-panel" : ""}`} role="tabpanel" aria-labelledby={`${activeTab}-tab`} tabIndex={0}>{activeTab === "overview" && <><OverviewTab itinerary={itinerary} runId={runId} isOffline={isOffline} onTabChange={switchTab} onInlineUpdate={onInlineUpdate} onQuickEdit={onQuickEdit} /><AsyncPanel label="资料复核" resetKey={`${runId ?? ""}:${activeTab}`}><JourneyResearch key={`refresh-${runId}`} mode="refresh" itinerary={itinerary} runId={runId} onUpdated={onMapUpdated} /></AsyncPanel></>}{activeTab === "map" && <ErrorBoundary label="行程地图" resetKey={`${runId ?? ""}:${activeTab}`}><Suspense fallback={<p className="map-loading" role="status">正在载入行程地图…</p>}><ItineraryMap itinerary={itinerary} runId={runId} onUpdated={onMapUpdated} initialSelectedId={initialMapEntryId} isOffline={isOffline} onQuickEdit={onQuickEdit} onAddToWishlist={onAddToWishlist} /></Suspense></ErrorBoundary>}{activeTab === "transport" && <><TransportTab itinerary={itinerary} runId={runId} onUpdated={onMapUpdated} isUpdating={isUpdating} pendingSections={pendingSections} isOffline={isOffline} onQuickEdit={onQuickEdit} /><AsyncPanel label="航班服务" resetKey={`${runId ?? ""}:${activeTab}`}><FlightQuotes key={runId} itinerary={itinerary} isOffline={isOffline} /></AsyncPanel></>}{activeTab === "days" && <DaysTab key={runId ?? "no-run"} itinerary={itinerary} runId={runId} onUpdated={onMapUpdated} onQuickEdit={onQuickEdit} onReplanFromNow={onReplanFromNow} onAddToWishlist={onAddToWishlist} onInlineUpdate={onInlineUpdate} initialPortable={initialPortable} onPortableChange={onPortableChange} isOffline={isOffline} isUpdating={isUpdating} wishlist={wishlist} />}{activeTab === "budget" && <><BudgetTab itinerary={itinerary} isOffline={isOffline} /><AsyncPanel label="住宿查询" resetKey={`${runId ?? ""}:${activeTab}`}><JourneyResearch key={`hotels-${runId}`} mode="hotels" itinerary={itinerary} runId={runId} onUpdated={onMapUpdated} /></AsyncPanel></>}{activeTab === "sources" && <SourcesTab itinerary={itinerary} />}{activeTab === "prepare" && <AsyncPanel label="行前准备" resetKey={`${runId ?? ""}:${activeTab}`}><TripPreparation key={runId} runId={runId} sessionId={sessionId} budget={itinerary.budget} itinerary={itinerary} /></AsyncPanel>}</div>
    </aside>
  );
}
