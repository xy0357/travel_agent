import { useEffect, useRef, useState } from "react";
import { RefreshCw } from "lucide-react";
import { api } from "../lib/api";
import type { CapabilityModule } from "../lib/api";

function capabilityStatusLabel(status: CapabilityModule["status"]): string {
  return {
    ready: "可用",
    configured: "已配置",
    degraded: "部分可用",
    unavailable: "不可用",
    unknown: "待确认",
  }[status];
}

function queryStatusLabel(status: string): string {
  return ({
    success: "成功",
    pending: "待判定",
    returned: "已返回内容",
    empty: "返回空结果",
    auth_required: "需要登录",
    access_restricted: "访问受限",
    timeout: "查询超时",
    failed: "查询失败",
  } as Record<string, string>)[status] ?? "待确认";
}

export function CapabilityStatusPanel({
  profileId,
  refreshKey = 0,
}: {
  profileId?: string;
  refreshKey?: number;
}) {
  const [modules, setModules] = useState<CapabilityModule[]>([]);
  const [checkedAt, setCheckedAt] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const requestIdRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
    };
  }, []);

  const refresh = async () => {
    const requestId = ++requestIdRef.current;
    setLoading(true);
    setError("");
    try {
      const result = await api.getCapabilities(profileId);
      if (!mountedRef.current || requestId !== requestIdRef.current) return;
      setModules(result.modules);
      setCheckedAt(result.checked_at);
    } catch {
      if (!mountedRef.current || requestId !== requestIdRef.current) return;
      setError("状态读取失败，请确认后端服务正在运行。");
    } finally {
      if (mountedRef.current && requestId === requestIdRef.current) {
        setLoading(false);
      }
    }
  };

  useEffect(() => { void refresh(); }, [profileId, refreshKey]);

  const ollama = modules.find((module) => module.id === "ollama");
  const ollamaDetails = ollama?.details ?? {};
  const contextLength = typeof ollamaDetails.context_length === "number" ? ollamaDetails.context_length : null;
  const requestedContext = typeof ollamaDetails.requested_context_length === "number" ? ollamaDetails.requested_context_length : null;
  const vramRatio = typeof ollamaDetails.vram_residency_ratio === "number" ? ollamaDetails.vram_residency_ratio : null;
  const amap = modules.find((module) => module.id === "amap");
  const amapConfigured = amap?.status === "configured" || amap?.status === "ready";
  const coreFreeReady = ["open_meteo", "rail", "osm"].every((id) =>
    modules.some((module) => module.id === id && module.configured !== false),
  );
  const modeSummary = amapConfigured
    ? "当前模式：完整增强模式（高德路线/底图 + 外部资料工具已配置）"
    : coreFreeReady
      ? "当前模式：最小可运行模式（免高德/攻略 Key，支持模型规划、免费天气、12306 与导出）"
      : "当前模式：最小可运行模式（请检查本机模型或 Node MCP 运行依赖）";

  return <section className="capability-panel" aria-label="运行能力状态">
    <div className="capability-panel-heading"><div><h3>运行状态</h3><p>只读检查，不会启动模型或调用收费搜索。</p></div><button type="button" className="capability-refresh" onClick={() => void refresh()} disabled={loading} aria-label="刷新运行状态"><RefreshCw size={15} className={loading ? "is-spinning" : ""} />刷新</button></div>
    {modules.length > 0 && <p className="capability-mode-summary" role="status">{modeSummary}</p>}
    {loading && modules.length === 0 && <p className="capability-feedback" role="status">正在检查本机服务…</p>}
    {error && <p className="capability-feedback capability-error" role="alert">{error}</p>}
    {modules.length > 0 && <ul className="capability-list">{modules.map((module) => {
      const details = module.details ?? {};
      return <li key={module.id} className="capability-row">
      <div className="capability-row-top"><strong>{module.label}</strong><span className={`capability-badge capability-${module.status}`}>{capabilityStatusLabel(module.status)}</span></div>
      <p>{module.reason}</p>
      {module.status !== "ready" && typeof details.setup_hint === "string" && details.setup_hint && (
        <p className="capability-setup-hint">配置指引：{details.setup_hint}</p>
      )}
      {module.id === "ollama" && typeof ollamaDetails.recovery_hint === "string" &&
        <p className="capability-recovery" role="note">恢复建议：{ollamaDetails.recovery_hint}</p>}
      {details.last_query && <p className="capability-query-status">
        最近查询：协议{queryStatusLabel(details.last_query.protocol_status)} / 内容{queryStatusLabel(details.last_query.content_status)}
        {details.last_query.attempted_at && (
          <time dateTime={details.last_query.attempted_at}> · {new Date(details.last_query.attempted_at).toLocaleString("zh-CN", { hour12: false })}</time>
        )}
        {details.last_query.error_code && <span> · {details.last_query.error_code}</span>}
      </p>}
      {details.last_detail && <p className="capability-query-status">
        最近正文读取：协议{queryStatusLabel(details.last_detail.protocol_status)} / 内容{queryStatusLabel(details.last_detail.content_status)}
        {details.last_detail.attempted_at && (
          <time dateTime={details.last_detail.attempted_at}> · {new Date(details.last_detail.attempted_at).toLocaleString("zh-CN", { hour12: false })}</time>
        )}
        {details.last_detail.error_code && <span> · {details.last_detail.error_code}</span>}
      </p>}
      {module.id === "ollama" && module.configured !== false && <div className="capability-facts">
        {typeof ollamaDetails.model === "string" && ollamaDetails.model && <span>已加载 {ollamaDetails.model}</span>}
        {contextLength !== null ? <span>实际上下文 {contextLength.toLocaleString("zh-CN")} tokens</span> : <span>实际上下文未知</span>}
        {requestedContext !== null && <span>请求上下文 {requestedContext.toLocaleString("zh-CN")} tokens</span>}
        {vramRatio !== null && <span>显存驻留参考 {Math.round(vramRatio * 100)}%</span>}
      </div>}
    </li>;
    })}</ul>}
    {checkedAt && <p className="capability-checked">上次检查 {new Date(checkedAt).toLocaleTimeString("zh-CN", { hour12: false })}</p>}
  </section>;
}
