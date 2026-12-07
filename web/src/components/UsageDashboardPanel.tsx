import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { api } from "../lib/api";
import type { UsageSummaryResponse } from "../lib/api";
import { ExpandableCard } from "./motion";

export function UsageDashboardPanel() {
  const [summary, setSummary] = useState<UsageSummaryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const refresh = async () => {
    setLoading(true);
    setError("");
    try {
      const data = await api.getUsageSummary();
      if (!data || typeof data.total_tokens !== "number") {
        setSummary(null);
        return;
      }
      setSummary({
        ...data,
        total_runs: typeof data.total_runs === "number" ? data.total_runs : 0,
        runs_with_usage: typeof data.runs_with_usage === "number" ? data.runs_with_usage : 0,
        total_prompt_tokens: typeof data.total_prompt_tokens === "number" ? data.total_prompt_tokens : 0,
        total_completion_tokens: typeof data.total_completion_tokens === "number" ? data.total_completion_tokens : 0,
        total_cached_tokens: typeof data.total_cached_tokens === "number" ? data.total_cached_tokens : 0,
        cache_hit_rate: typeof data.cache_hit_rate === "number" ? data.cache_hit_rate : 0,
        estimated_cost_cny: typeof data.estimated_cost_cny === "number" ? data.estimated_cost_cny : null,
        unpriced_tokens: typeof data.unpriced_tokens === "number" ? data.unpriced_tokens : 0,
        pricing_note: typeof data.pricing_note === "string" ? data.pricing_note : "",
        by_model: Array.isArray(data.by_model) ? data.by_model : [],
        recent_runs: Array.isArray(data.recent_runs) ? data.recent_runs : [],
      });
    } catch {
      setError("用量统计读取失败，请确认后端服务正在运行。");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

  return (
    <section className="usage-panel" aria-label="个人 Token 与费用统计">
      <div className="capability-panel-heading">
        <div>
          <h3>个人 Token 与费用统计</h3>
          <p>汇总本机保留的个人运行记录，按静态价格表估算，仅供参考。</p>
        </div>
        <button
          type="button"
          className="capability-refresh"
          onClick={() => void refresh()}
          disabled={loading}
          aria-label="刷新 Token 用量统计"
        >
          <RefreshCw size={15} className={loading ? "is-spinning" : ""} />
          刷新
        </button>
      </div>

      {error && (
        <p className="capability-feedback capability-error" role="alert">
          {error}
        </p>
      )}

      {loading && !summary ? (
        <p className="capability-feedback" role="status">
          正在汇总个人用量…
        </p>
      ) : summary ? (
        <div className="usage-body">
          <div className="usage-kpi-grid">
            <div className="usage-kpi-card">
              <span>统计轮次</span>
              <strong>{summary.total_runs} 次</strong>
              <small>{summary.runs_with_usage} 次含用量明细</small>
            </div>
            <div className="usage-kpi-card">
              <span>累计 Token</span>
              <strong>{summary.total_tokens.toLocaleString("zh-CN")}</strong>
              <small>输入 {summary.total_prompt_tokens.toLocaleString("zh-CN")} · 输出 {summary.total_completion_tokens.toLocaleString("zh-CN")}</small>
            </div>
            <div className="usage-kpi-card">
              <span>缓存命中</span>
              <strong>{Math.round(summary.cache_hit_rate * 100)}%</strong>
              <small>已命中 {summary.total_cached_tokens.toLocaleString("zh-CN")}</small>
            </div>
            <div className="usage-kpi-card is-accent">
              <span>{summary.unpriced_tokens > 0 && summary.estimated_cost_cny !== null ? "已知单价小计" : "估算费用"}</span>
              <strong>{summary.estimated_cost_cny === null ? "单价未知" : `¥${summary.estimated_cost_cny.toFixed(4)}`}</strong>
              <small>{summary.unpriced_tokens > 0
                ? `${summary.unpriced_tokens.toLocaleString("zh-CN")} tokens 单价未知`
                : "本地 / 免费模型计 ¥0"}
              </small>
            </div>
          </div>

          {summary.external_quotas && (
            <div className="usage-kpi-grid" aria-label="外部数据源配额" style={{ marginTop: "0.75rem" }}>
              {summary.external_quotas.flyai && (
                <div className="usage-kpi-card">
                  <span>飞猪 FlyAI 今日额度</span>
                  <strong>{summary.external_quotas.flyai.used} / {summary.external_quotas.flyai.limit}</strong>
                  <small>剩余 {summary.external_quotas.flyai.remaining} 次 · {summary.external_quotas.flyai.period_key}</small>
                </div>
              )}
              {summary.external_quotas.tavily && (
                <div className="usage-kpi-card">
                  <span>Tavily 本月额度</span>
                  <strong>{summary.external_quotas.tavily.used} / {summary.external_quotas.tavily.limit}</strong>
                  <small>剩余 {summary.external_quotas.tavily.remaining} 次 · {summary.external_quotas.tavily.period_key}</small>
                </div>
              )}
            </div>
          )}

          {summary.by_model.length > 0 && (
            <ul className="usage-model-list" aria-label="按模型统计">
              {summary.by_model.map((row) => (
                <li key={row.model} className="usage-model-row">
                  <div className="usage-model-head">
                    <strong>{row.model}</strong>
                    {row.estimated_cost_cny == null ? (
                      <span className="usage-model-tag">单价未知</span>
                    ) : (
                      <span className={`usage-model-tag ${row.is_free_or_local ? "is-free" : "is-paid"}`}>
                        {row.is_free_or_local ? "免费 / 本地" : `约 ¥${row.estimated_cost_cny.toFixed(4)}`}
                      </span>
                    )}
                  </div>
                  <p className="usage-model-meta">
                    {row.runs} 次 · 共 {row.total_tokens.toLocaleString("zh-CN")} tokens
                    （输入 {row.prompt_tokens.toLocaleString("zh-CN")} / 缓存 {row.cached_tokens.toLocaleString("zh-CN")} / 输出 {row.completion_tokens.toLocaleString("zh-CN")}）
                  </p>
                </li>
              ))}
            </ul>
          )}

          {summary.recent_runs.length > 0 && (
            <ExpandableCard
              className="usage-recent-runs"
              title="最近运行明细"
              subtitle={`${summary.recent_runs.length} 条记录`}
            >
              <ul>
                {summary.recent_runs.map((run) => (
                  <li key={run.run_id}>
                    <div>
                      <strong>{run.destination_hint ? `${run.destination_hint} · ` : ""}{run.query || run.run_id}</strong>
                      <small>{run.model} · {run.status}</small>
                    </div>
                    <span>
                      {run.total_tokens.toLocaleString("zh-CN")} tokens
                      {run.estimated_cost_cny == null ? "" : ` · ¥${run.estimated_cost_cny.toFixed(4)}`}
                    </span>
                  </li>
                ))}
              </ul>
            </ExpandableCard>
          )}

          <p className="usage-pricing-note">{summary.pricing_note}</p>
        </div>
      ) : null}
    </section>
  );
}
