import { useEffect, useState } from "react";
import { AlarmClock, Building2, CalendarClock, Download, Plane, Sparkles, TrainFront } from "lucide-react";
import { api, safeHttpUrl } from "../lib/api";
import type { RunInsightsResponse } from "../lib/api";

type DomesticInsightsPanelProps = {
  runId?: string | null;
  mode: "overview" | "transport" | "prepare";
  isOffline?: boolean;
  onQuickEdit?: (prompt: string) => void;
};

export function DomesticInsightsPanel({
  runId,
  mode,
  isOffline = false,
  onQuickEdit,
}: DomesticInsightsPanelProps) {
  const [insights, setInsights] = useState<RunInsightsResponse | null>(null);
  const [loadedRunId, setLoadedRunId] = useState<string | null>(null);

  useEffect(() => {
    if (!runId || isOffline) {
      setInsights(null);
      setLoadedRunId(null);
      return;
    }
    let active = true;
    api
      .getRunInsights(runId)
      .then((data) => {
        if (!active) return;
        setInsights(data);
        setLoadedRunId(runId);
      })
      .catch(() => {
        if (!active) return;
        setInsights(null);
        setLoadedRunId(runId);
      });
    return () => {
      active = false;
    };
  }, [runId, isOffline]);

  if (!runId || isOffline || loadedRunId !== runId || !insights) {
    return null;
  }

  const dateInfo = insights.date_insights;
  const holidays = Array.isArray(dateInfo?.holidays) ? dateInfo.holidays : [];
  const workdayAdjustments = Array.isArray(dateInfo?.workday_adjustments)
    ? dateInfo.workday_adjustments
    : [];
  const crowdTips = Array.isArray(dateInfo?.crowd_tips) ? dateInfo.crowd_tips : [];
  const alerts = Array.isArray(insights.booking_alerts) ? insights.booking_alerts : [];
  const lodging = insights.lodging_advice ?? null;
  const hotels = Array.isArray(lodging?.hotels) ? lodging.hotels : [];
  const compare = insights.transport_comparison ?? null;
  const compareOptions = Array.isArray(compare?.options) ? compare.options : [];

  if (mode === "overview") {
    const showDates =
      Boolean(dateInfo) &&
      (holidays.length > 0 ||
        workdayAdjustments.length > 0 ||
        (Boolean(dateInfo.peak_level) && dateInfo.peak_level !== "normal") ||
        crowdTips.length > 0);
    const hasOverviewContent = showDates || alerts.length > 0 || Boolean(lodging);
    if (!hasOverviewContent) {
      return null;
    }
    return (
      <section className="domestic-insights-panel" aria-label="国内防踩坑决策助手">
        {showDates && dateInfo && (
          <article className={`insight-card insight-peak-${dateInfo.peak_level}`}>
            <div className="insight-card-head">
              <strong>
                <CalendarClock size={15} aria-hidden="true" />
                <span>日期拥挤度与调休预警</span>
              </strong>
              <span className={`insight-badge is-${dateInfo.peak_level}`}>
                {dateInfo.peak_level === "holiday"
                  ? "法定节假日"
                  : dateInfo.peak_level === "peak_season"
                    ? "旺季错峰提示"
                    : dateInfo.peak_level === "weekend"
                      ? "周末客流"
                      : "常规日期"}
              </span>
            </div>
            <p className="insight-summary">{dateInfo.summary}</p>
            {(holidays.length > 0 || workdayAdjustments.length > 0) && (
              <div className="insight-chip-row">
                {holidays.map((item) => (
                  <span className="insight-chip is-accent" key={`${item.date}-${item.name}`}>
                    {item.date} · {item.name}
                  </span>
                ))}
                {workdayAdjustments.map((item) => (
                  <span className="insight-chip is-warn" key={`${item.date}-${item.note}`}>
                    {item.date} · {item.note}
                  </span>
                ))}
              </div>
            )}
            {crowdTips.length > 0 && (
              <ul className="insight-tips">
                {crowdTips.map((tip) => (
                  <li key={tip}>{tip}</li>
                ))}
              </ul>
            )}
          </article>
        )}

        {alerts.length > 0 && (
          <article className="insight-card">
            <div className="insight-card-head">
              <strong>
                <AlarmClock size={15} aria-hidden="true" />
                <span>热门景区放票与闭馆核验</span>
              </strong>
              <a
                className="insight-export-link"
                href={api.exportItineraryUrl(runId, "booking-ics")}
                download
              >
                <Download size={13} aria-hidden="true" />
                <span>导出放票提醒 .ics</span>
              </a>
            </div>
            <ul className="insight-alert-list">
              {alerts.map((alert) => (
                <li
                  key={`${alert.id}-${alert.day_index}`}
                  className={
                    alert.closed_conflict
                      ? "is-conflict"
                      : alert.urgent
                        ? "is-urgent"
                        : undefined
                  }
                >
                  <div className="insight-alert-top">
                    <strong>{alert.name}</strong>
                    <span
                      className={`insight-badge ${
                        alert.closed_conflict ? "is-conflict" : alert.urgent ? "is-urgent" : "is-info"
                      }`}
                    >
                      {alert.status_label}
                    </span>
                  </div>
                  <p className="insight-meta-line">
                    游览日 {alert.visit_date} · 提前 {alert.advance_days} 天（{alert.book_on_date}{" "}
                    {alert.release_time} 放票） · 渠道：{alert.channel}
                  </p>
                </li>
              ))}
            </ul>
          </article>
        )}

        {lodging && (
          <article className="insight-card">
            <div className="insight-card-head">
              <strong>
                <Building2 size={15} aria-hidden="true" />
                <span>酒店质心选址建议</span>
              </strong>
              <span className="insight-badge is-info">
                锚点：{lodging.anchor_name} · 省通勤约 {lodging.commute_saved_min_per_day} 分/天
              </span>
            </div>
            <p className="insight-summary">{lodging.recommendation}</p>
            <p className="insight-meta-line">
              覆盖 {lodging.sight_count} 处景点，平均距质心 {lodging.avg_distance_km} km（最远{" "}
              {lodging.max_distance_km} km）
            </p>
            {hotels.length > 0 && (
              <div className="insight-hotel-list">
                {hotels.map((hotel) => (
                  <div className="insight-hotel-card" key={`${hotel.name}-${hotel.address}`}>
                    <div className="insight-hotel-main">
                      <strong>{hotel.name}</strong>
                      <small>
                        {hotel.star ? `${hotel.star} · ` : ""}
                        {hotel.nearby_poi || hotel.address}
                        {typeof hotel.distance_to_centroid_km === "number"
                          ? ` · 距质心 ${hotel.distance_to_centroid_km} km`
                          : ""}
                      </small>
                    </div>
                    <div className="insight-hotel-actions">
                      {typeof hotel.price_cny === "number" && (
                        <strong className="insight-price">¥{Math.round(hotel.price_cny)} 起</strong>
                      )}
                      {(() => {
                        const safeUrl = safeHttpUrl(hotel.url);
                        return safeUrl ? (
                          <a href={safeUrl} target="_blank" rel="noopener noreferrer">
                            飞猪详情
                          </a>
                        ) : null;
                      })()}
                      {onQuickEdit && (
                        <button
                          type="button"
                          onClick={() => onQuickEdit(`将住宿改为${hotel.name}`)}
                        >
                          选用此酒店
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </article>
        )}
      </section>
    );
  }

  if (mode === "transport") {
    if (!compare || compareOptions.length === 0) {
      return null;
    }
    return (
      <section className="domestic-insights-panel" aria-label="门到门交通耗时对比">
        <article className="insight-card">
          <div className="insight-card-head">
            <strong>
              <TrainFront size={15} aria-hidden="true" />
              <span>
                门到门交通耗时对比 · {compare.origin} → {compare.destination}
                {compare.departure_date ? ` · ${compare.departure_date}` : ""}
              </span>
            </strong>
            {!compare.has_flight_quote && onQuickEdit && (
              <button
                type="button"
                className="insight-action-btn"
                onClick={() =>
                  onQuickEdit(`@飞猪 查询${compare.departure_date ? `${compare.departure_date} ` : ""}${compare.origin}到${compare.destination}直飞低价机票`)
                }
              >
                <Plane size={13} aria-hidden="true" />
                <span>@飞猪 补查实时机票</span>
              </button>
            )}
          </div>
          <p className="insight-summary">{compare.verdict}</p>
          <div className="insight-compare-grid">
            {compareOptions.map((opt) => {
              const isBest = opt.mode === compare.recommended_mode;
              return (
                <div className={`insight-compare-item ${isBest ? "is-recommended" : ""}`} key={opt.mode}>
                  <div className="insight-compare-top">
                    <strong>{opt.mode === "rail" && !opt.verified ? "高铁 / 动车（规划估算）" : opt.label}</strong>
                    {isBest && (
                      <span className="insight-badge is-info">
                        <Sparkles size={11} aria-hidden="true" /> 门到门优先
                      </span>
                    )}
                  </div>
                  <div className="insight-compare-metric">
                    <span>门到门总耗时</span>
                    <strong>{opt.door_to_door_label}</strong>
                  </div>
                  <p className="insight-meta-line">
                    纯运行 {opt.line_haul_label} + 安检候车/接驳缓冲 {opt.buffer_min} 分钟
                    {typeof opt.cost_cny === "number" ? ` · 参考 ¥${Math.round(opt.cost_cny)}` : ""}
                  </p>
                  {opt.sample && <p className="insight-meta-line">参考班次：{opt.sample}</p>}
                  {opt.note && <p className="insight-meta-line">{opt.note}</p>}
                </div>
              );
            })}
          </div>
        </article>
      </section>
    );
  }

  if (alerts.length === 0) {
    return null;
  }
  return (
    <section className="domestic-insights-panel" aria-label="放票抢票日历提醒">
      <article className="insight-card">
        <div className="insight-card-head">
          <strong>
            <AlarmClock size={15} aria-hidden="true" />
            <span>预约放票提醒清单</span>
          </strong>
          <div className="insight-chip-row">
            <a
              className="insight-export-link"
              href={api.exportItineraryUrl(runId, "booking-ics")}
              download
            >
              <Download size={13} aria-hidden="true" />
              <span>放票提醒 .ics</span>
            </a>
            <a
              className="insight-export-link"
              href={api.exportItineraryUrl(runId, "ics", { includeBooking: true })}
              download
            >
              <Download size={13} aria-hidden="true" />
              <span>行程+放票日历 .ics</span>
            </a>
          </div>
        </div>
        <ul className="insight-alert-list">
          {alerts.map((alert) => (
            <li key={`${alert.id}-${alert.day_index}`}>
              <strong>{alert.name}</strong>：{alert.book_on_date} {alert.release_time}（{alert.channel}）
            </li>
          ))}
        </ul>
      </article>
    </section>
  );
}
