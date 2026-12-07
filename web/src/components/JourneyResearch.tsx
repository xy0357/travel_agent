import { useEffect, useRef, useState } from "react";
import { RefreshCw, History, MapPin } from "lucide-react";
import type { Itinerary } from "../types";
import MarkdownContent from "./MarkdownContent";
import { ExpandableCard } from "./motion";

interface Proposal {
  proposal_id?: string;
  base_revision?: string;
  revision?: string;
  itinerary?: unknown;
  changes?: { category: string; before: unknown; after: unknown }[];
  notes?: string[];
  conflicts?: { message: string }[];
  versions?: { id: string; created_at: string }[];
}

function overview(category: string, value: unknown): string {
  if (!value) return "尚无资料";
  if (category === "天气" && Array.isArray(value)) return value.map((row, i) => `${i + 1}日：${row?.text || "未知"} ${row?.temp_min ?? "?"}–${row?.temp_max ?? "?"}℃`).join("；");
  if (category === "铁路" && Array.isArray(value)) return value.map(row => row.summary).join("；") || "尚未复核";
  const state = value as { offers?: { name: string; total_reference: number }[] };
  return state.offers?.map(offer => `${offer.name}：¥${offer.total_reference}`).join("；") || "暂无可核验候选";
}

function RailEvidence({ value }: { value: unknown }) {
  if (!Array.isArray(value)) return null;
  return value.map((row, index) => (
    <ExpandableCard key={index} className="research-rail-evidence" title={`查看第 ${index + 1} 次班次查询资料`}>
      {[["原查询", row.previous_data], ["本次查询", row.latest_data]].map(([label, data]) => typeof data === "string" ? <div key={label}><strong>{label}</strong><MarkdownContent content={data.slice(0, 6000)} /></div> : null)}
      <p>查询结果不代表已选定或已购买班次；资料变化时请在12306核对。</p>
    </ExpandableCard>
  ));
}

export function JourneyResearch({ itinerary, runId, onUpdated, mode }: { itinerary: Itinerary; runId?: string | null; onUpdated?: (raw: unknown, runId: string) => void; mode: "hotels" | "refresh" }) {
  const [rooms, setRooms] = useState(String(itinerary.hotelSearch?.rooms ?? 1));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [proposal, setProposal] = useState<Proposal | null>(null);
  const [versions, setVersions] = useState<Proposal | null>(null);
  const [categories, setCategories] = useState(["weather", "rail", "hotel"]);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), [runId]);

  const request = async (body: Record<string, unknown>) => {
    if (!runId) return;
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setBusy(true); setError("");
    try {
      const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/research`, { method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal, body: JSON.stringify(body) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.message || data.error?.message || "操作未完成，请刷新行程后重试。");
      if (controller.signal.aborted) return;
      if (body.action === "versions") setVersions(data);
      else if (body.action === "refresh") setProposal(data);
      else { onUpdated?.(data.itinerary, runId); setProposal(null); setVersions(null); }
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "查询暂不可用。");
    } finally {
      if (active.current === controller) setBusy(false);
    }
  };

  const requestId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, "0")).join("");

  if (mode === "hotels") {
    const state = itinerary.hotelSearch;
    return <section className="journey-research" aria-label="酒店参考报价"><h3>住宿候选与参考报价</h3><p>先核对房间数，再查询。每晚价 × 房间数 × 晚数；税费未知，候选不代表已预订。</p>
      <div className="research-controls"><label>房间数 <select value={rooms} onChange={event => setRooms(event.target.value)} disabled={busy}>{[1, 2, 3, 4, 5].map(n => <option key={n} value={n}>{n} 间</option>)}</select></label><button disabled={busy || !runId} onClick={() => void request({ action: "hotels", rooms: Number(rooms) })}>{busy ? "正在核验住宿…" : "查询住宿报价"}</button></div>
      {state?.area && <p><MapPin size={15} />参考区域：{state.area} · RollingGo · 查询于 {new Date(state.fetchedAt).toLocaleString("zh-CN")}</p>}
      {state?.checkIn && <p>{state.checkIn} 入住 → {state.checkOut} 离店 · {state.nights} 晚 · {state.rooms} 间 · 每间 {state.adultsPerRoom} 位成人</p>}
      {state?.notes.map(note => <p key={note}>{note}</p>)}
      {state?.offers.map(offer => <article className="hotel-offer" key={offer.id}><h4>{offer.name}</h4><p>{offer.address} · 直线约 {offer.distance ?? "?"} 公里（坐标系未确认，距离仅作近似筛选）</p><p>{offer.roomName} · {offer.breakfast}</p><p>{offer.cancellation}</p><p><strong>¥{offer.perNight}/间夜 · 全程参考 ¥{offer.total}</strong> · 税费待确认</p><button disabled={busy || !runId || state.selectedId === offer.id} onClick={() => void request({ action: "select_hotel", offer_id: offer.id })}>{state.selectedId === offer.id ? "已用于住宿估算" : "以此估算住宿"}</button></article>)}
      {state && !state.offers.length && <p>暂无通过位置与房型核验的报价；可补充需求或稍后重查。</p>}
      {error && <p role="alert" className="research-error">{error}</p>}
    </section>;
  }
  return <section className="journey-research" aria-label="行前资料复核"><h3>行前复核</h3><p>只更新选中的资料，不重新生成行程。核对差异后决定是否采用，旧版本会保留。</p><div className="research-controls">{[["weather", "天气"], ["rail", "铁路"], ["hotel", "住宿"]].map(([value, label]) => <label key={value}><input type="checkbox" checked={categories.includes(value)} onChange={event => setCategories(current => event.target.checked ? [...current, value] : current.filter(v => v !== value))} disabled={busy} />{label}</label>)}</div>
    <div className="research-controls"><button disabled={busy || !runId || !categories.length} onClick={() => void request({ action: "refresh", categories, request_id: requestId() })}><RefreshCw size={15} />{busy ? "正在查询资料…" : "复核所选资料"}</button><button disabled={busy || !runId} onClick={() => void request({ action: "versions" })}><History size={15} />版本记录</button></div>
    {error && <p role="alert" className="research-error">{error}</p>}
    {proposal && <div className="research-proposal"><h4>本次复核结果</h4>{!proposal.changes?.length && <p>资料内容未发生变化。</p>}{proposal.changes?.map(change => <div key={change.category}><strong>{change.category}</strong><p>原资料：{overview(change.category, change.before)}</p><p>新资料：{overview(change.category, change.after)}</p>{change.category === "铁路" && <RailEvidence value={change.after} />}</div>)}{proposal.notes?.map(note => <p key={note}>{note}</p>)}{proposal.conflicts?.length ? <p role="status">校验发现 {proposal.conflicts.length} 项需调整内容，请先核对行程；采用资料不会自动重排。</p> : null}<button disabled={busy} onClick={() => void request({ action: "apply", proposal_id: proposal.proposal_id, base_revision: proposal.base_revision })}>采用本次资料</button><button disabled={busy} onClick={() => setProposal(null)}>保留原行程</button></div>}
    {versions && <div><h4>已保存的复核与住宿版本</h4>{!versions.versions?.length && <p>暂无版本记录。</p>}{versions.versions?.map(version => <p key={version.id}>{new Date(version.created_at).toLocaleString("zh-CN")} <button disabled={busy} onClick={() => void request({ action: "restore", proposal_id: version.id, base_revision: versions.revision })}>恢复操作前版本</button></p>)}</div>}
  </section>;
}
