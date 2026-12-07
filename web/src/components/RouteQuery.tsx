import { useEffect, useRef, useState } from "react";
import type { Itinerary } from "../types";
import "./route-query.css";

type RouteCoverage = NonNullable<Itinerary["transportCoverage"]>[number];
type RouteMode = "transit" | "walking" | "driving";

export function RouteQuery({ leg, date, runId, onUpdated }: {
  leg: RouteCoverage;
  date?: string;
  runId?: string | null;
  onUpdated?: (raw: unknown, runId: string) => void;
}) {
  const [mode, setMode] = useState<RouteMode>(leg.mode === "walking" || leg.mode === "driving" ? leg.mode : "transit");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const active = useRef<AbortController | null>(null);
  useEffect(() => {
    active.current?.abort();
    active.current = null;
    setBusy(false);
    setError("");
    setNotice("");
    return () => { active.current?.abort(); active.current = null; };
  }, [runId, leg.id, date]);

  const cancel = () => { active.current?.abort(); active.current = null; setBusy(false); };
  const query = async () => {
    if (!runId || !onUpdated || !date || !leg.id || active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setBusy(true);
    setError("");
    setNotice("");
    const post = async (body: Record<string, unknown>) => {
      const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/research`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        signal: controller.signal, body: JSON.stringify(body),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.message || data.error?.message || "本段路线暂未查到，请稍后重试。");
      return data;
    };
    try {
      const current = await post({ action: "versions" });
      if (controller.signal.aborted || active.current !== controller) return;
      if (typeof current.revision !== "string" || !current.revision) throw new Error("未能读取当前行程，请刷新后重试。");
      const requestId = Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, "0")).join("");
      const result = await post({ action: "route", leg_id: leg.id, day_index: leg.dayIndex, date,
        mode, base_revision: current.revision, request_id: requestId });
      if (controller.signal.aborted || active.current !== controller) return;
      if (result.run_id !== runId || !result.itinerary || result.applied !== true) throw new Error("本段查询与当前行程不一致，请刷新后重试。");
      onUpdated(result.itinerary, runId);
      const details = [...(Array.isArray(result.notes) ? result.notes.filter((note: unknown) => typeof note === "string") : []),
        ...(Array.isArray(result.conflicts) ? result.conflicts.flatMap((conflict: { message?: unknown }) => typeof conflict.message === "string" ? [conflict.message] : []) : [])];
      setNotice(details.length ? details.join("；") : "本段路线已更新，请核对耗时与行程衔接。");
    } catch (cause) {
      if (!controller.signal.aborted && active.current === controller) setError(cause instanceof Error ? cause.message : "本段路线暂未查到，请稍后重试。");
    } finally {
      if (active.current === controller) { active.current = null; setBusy(false); }
    }
  };

  return <section className="route-query" aria-label={`${leg.from}到${leg.to}路线查询`}>
    <div className="route-query-heading"><strong>{leg.from} → {leg.to}</strong><span>{date ?? "日期待确认"} · {leg.status === "verified" ? "路线已核验" : leg.status === "self_arranged" ? "自行安排" : "路线待确认"}</span></div>
    {leg.availableWindow && <p>可用窗口 {leg.availableWindow}{leg.arrivalDeadline ? ` · 须在 ${leg.arrivalDeadline} 前到达` : ""}</p>}
    {!leg.availableWindow && leg.arrivalDeadline && <p>须在 {leg.arrivalDeadline} 前到达</p>}
    <div className="route-query-controls">
      <label><span>交通方式</span><select value={mode} disabled={busy} onChange={event => setMode(event.target.value as RouteMode)}><option value="transit">公共交通</option><option value="driving">驾车 / 打车</option><option value="walking">步行</option></select></label>
      <button type="button" disabled={busy || !runId || !onUpdated || !date || !leg.id} onClick={() => void query()}>{busy ? "正在查询本段…" : "查询本段路线"}</button>
      {busy && <button type="button" onClick={cancel}>取消查询</button>}
    </div>
    {busy && <p role="status">正在查询 {leg.from} → {leg.to}，其他安排保留。</p>}
    {notice && <p role="status">{notice}</p>}
    {error && <p role="alert" className="route-query-error">{error}</p>}
    {!date && <small>明确出行日期后可查询本段路线。</small>}
    {!runId && <small>载入保存的行程后可查询本段路线。</small>}
  </section>;
}
