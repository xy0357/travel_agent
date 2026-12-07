import { useEffect, useState } from "react";
import { ArrowLeftRight, Sparkles } from "lucide-react";
import { WorkbenchDialog } from "./WorkbenchDialog";
import { api } from "../lib/api";
import { formatCurrency } from "../lib/format";
import { compareItineraries } from "../lib/itineraryCompare";
import { normalizeAgentItinerary } from "../lib/normalize";
import type { Itinerary } from "../types";

interface CandidatePlan {
  runId: string;
  label: string;
  itinerary: Itinerary;
}

export function ItineraryCompareDialog({
  currentItinerary,
  currentRunId,
  isOffline = false,
  onClose,
  onGenerateAlternative,
}: {
  currentItinerary: Itinerary;
  currentRunId: string | null;
  isOffline?: boolean;
  onClose: () => void;
  onGenerateAlternative?: () => void;
}) {
  const [candidates, setCandidates] = useState<CandidatePlan[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    if (isOffline) {
      setCandidates([]);
      setSelectedId("");
      setLoading(false);
      setError("离线模式下暂不支持跨运行方案对比。");
      return undefined;
    }
    let cancelled = false;
    setLoading(true);
    setError("");
    void api
      .listRuns({ limit: 40 })
      .then((runs) => {
        if (cancelled) return;
        const parsed: CandidatePlan[] = [];
        for (const run of runs) {
          if (run.run_id === currentRunId || !run.itinerary) continue;
          const norm = normalizeAgentItinerary(run.itinerary);
          if (!norm || !norm.days.length) continue;
          const timeTag = run.created_at
            ? new Date(run.created_at).toLocaleString("zh-CN", {
                month: "2-digit",
                day: "2-digit",
                hour: "2-digit",
                minute: "2-digit",
                hour12: false,
              })
            : run.run_id.slice(0, 6);
          const summary = run.query.replace(/\s+/g, " ").trim().slice(0, 22);
          parsed.push({
            runId: run.run_id,
            label: `${norm.destination || "行程"} · ${norm.days.length}天 · ${timeTag}${summary ? ` · ${summary}` : ""}`,
            itinerary: norm,
          });
        }
        parsed.sort((a, b) => {
          const sameDestA = a.itinerary.destination === currentItinerary.destination ? 0 : 1;
          const sameDestB = b.itinerary.destination === currentItinerary.destination ? 0 : 1;
          return sameDestA - sameDestB;
        });
        setCandidates(parsed);
        setSelectedId((prev) => (parsed.some((c) => c.runId === prev) ? prev : parsed[0]?.runId ?? ""));
      })
      .catch(() => {
        if (!cancelled) setError("历史行程列表载入失败，请确认后端服务正在运行。");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [currentRunId, currentItinerary.destination, isOffline]);

  const selectedPlan = candidates.find((item) => item.runId === selectedId) ?? null;
  const cmp = selectedPlan ? compareItineraries(currentItinerary, selectedPlan.itinerary) : null;

  return (
    <WorkbenchDialog title="A / B 行程方案对比" onClose={onClose} className="compare-dialog">
      <div className="dialog-content compare-dialog-body">
        <div className="compare-toolbar">
          <div className="compare-picker">
            <label htmlFor="compare-plan-select">对比方案 B</label>
            <select
              id="compare-plan-select"
              value={selectedId}
              disabled={loading || candidates.length === 0}
              onChange={(event) => setSelectedId(event.target.value)}
            >
              {candidates.length === 0 ? (
                <option value="">{loading ? "正在读取历史方案…" : "暂无可对比的其他方案"}</option>
              ) : (
                candidates.map((cand) => (
                  <option key={cand.runId} value={cand.runId}>
                    {cand.label}
                  </option>
                ))
              )}
            </select>
          </div>
          {onGenerateAlternative && (
            <button
              type="button"
              className="compare-alt-btn"
              onClick={() => {
                onClose();
                onGenerateAlternative();
              }}
            >
              <Sparkles size={14} />
              生成轻松 / 室内备选版
            </button>
          )}
        </div>

        {error && (
          <p className="capability-feedback capability-error" role="alert">
            {error}
          </p>
        )}

        {!loading && !selectedPlan && !error && (
          <div className="compare-empty">
            <ArrowLeftRight size={24} />
            <p>当前只有 1 份可用行程方案。点击右上角「生成轻松 / 室内备选版」或在群聊继续微调后再对比，即可直观查看差异。</p>
          </div>
        )}

        {selectedPlan && cmp && (
          <>
            <div className="compare-metrics-grid" aria-label="核心指标对比">
              <div className="compare-metric-card">
                <span>天数</span>
                <strong>
                  方案 A {cmp.leftDays} 天 / 方案 B {cmp.rightDays} 天
                </strong>
              </div>
              <div className="compare-metric-card">
                <span>参考总预算</span>
                <strong>
                  {cmp.leftCost !== null ? formatCurrency(cmp.leftCost) : "待定"}
                  {" vs "}
                  {cmp.rightCost !== null ? formatCurrency(cmp.rightCost) : "待定"}
                  {cmp.costDelta !== null && cmp.costDelta !== 0
                    ? ` (${cmp.costDelta > 0 ? `+¥${cmp.costDelta}` : `-¥${Math.abs(cmp.costDelta)}`})`
                    : ""}
                </strong>
              </div>
              <div className="compare-metric-card">
                <span>铁路班次 / 待确认项</span>
                <strong>
                  班次 {cmp.leftRailCount}:{cmp.rightRailCount} · 待确认 {cmp.leftUnconfirmed}:{cmp.rightUnconfirmed}
                </strong>
              </div>
            </div>

            <div className="compare-diff-chips">
              {cmp.sharedSights.length > 0 && (
                <div>
                  <span>共同景点：</span>
                  {cmp.sharedSights.join("、")}
                </div>
              )}
              {cmp.onlyInLeft.length > 0 && (
                <div className="is-left">
                  <span>仅方案 A（当前）：</span>
                  {cmp.onlyInLeft.join("、")}
                </div>
              )}
              {cmp.onlyInRight.length > 0 && (
                <div className="is-right">
                  <span>仅方案 B（对比）：</span>
                  {cmp.onlyInRight.join("、")}
                </div>
              )}
            </div>

            <div className="compare-columns">
              {[
                { key: "A", title: `方案 A（当前）· ${currentItinerary.destination}`, plan: currentItinerary },
                { key: "B", title: `方案 B（对比）· ${selectedPlan.itinerary.destination}`, plan: selectedPlan.itinerary },
              ].map((col) => (
                <section key={col.key} className="compare-card" aria-label={col.title}>
                  <h3>{col.title}</h3>
                  <small>{col.plan.dateRange}</small>
                  <div className="compare-days">
                    {col.plan.days.map((day, idx) => (
                      <div key={`${col.key}-${day.date}-${idx}`} className="compare-day-row">
                        <strong>
                          第 {idx + 1} 天 · {day.date} · {day.weather}
                        </strong>
                        <ul>
                          {day.items.map((item, itemIdx) => (
                            <li key={`${col.key}-${idx}-${itemIdx}-${item.title}-${item.start ?? ""}`}>
                              <span>{item.start ?? "全天"}</span>
                              <span>{item.title}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    ))}
                  </div>
                </section>
              ))}
            </div>
          </>
        )}
      </div>
    </WorkbenchDialog>
  );
}
