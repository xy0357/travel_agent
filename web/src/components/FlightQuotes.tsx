import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import type { Itinerary } from "../types";
import { safeHttpUrl } from "../lib/api";
import { ExpandableCard } from "./motion";

interface FlightState {
  configured: boolean;
  status: string;
  message: string;
  fetched_at?: string;
  offers?: { id: string; travelers: number; quote: { amount: number; currency: string; source_url: string; note: string } }[];
}

export function FlightQuotes({ itinerary, isOffline = false }: { itinerary: Itinerary; isOffline?: boolean }) {
  const [state, setState] = useState<FlightState | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [origin, setOrigin] = useState("");
  const [destination, setDestination] = useState("");
  const [departure, setDeparture] = useState(/^\d{4}-\d{2}-\d{2}$/.test(itinerary.days[0]?.date ?? "") ? itinerary.days[0].date : "");
  const [returnDate, setReturnDate] = useState("");
  const [travelers, setTravelers] = useState(itinerary.travelers?.toString() ?? "");
  const [refresh, setRefresh] = useState(0);
  const active = useRef<AbortController | null>(null);

  useEffect(() => {
    if (isOffline) {
      active.current?.abort();
      setBusy(false);
      setError("");
      setState({
        configured: false,
        status: "offline",
        message: "当前处于离线状态，航班实时报价暂不可查询。",
      });
      return;
    }
    const controller = new AbortController();
    active.current = controller;
    setError("");
    void fetch("/api/flight-quotes", { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error("航班服务状态读取失败，请稍后重试。");
      const result = await response.json() as FlightState;
      if (!controller.signal.aborted) setState(result);
    }).catch(cause => { if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "航班服务状态读取失败。"); });
    return () => active.current?.abort();
  }, [refresh, isOffline]);

  const search = async (event: FormEvent) => {
    event.preventDefault();
    if (isOffline) return;
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setBusy(true); setError("");
    try {
      const response = await fetch("/api/flight-quotes", { method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
        body: JSON.stringify({ origin, destination, travel_date: departure, travelers: Number(travelers), ...(returnDate ? { return_date: returnDate } : {}) }) });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error?.message || "航班报价查询失败。");
      if (!controller.signal.aborted) setState(result as FlightState);
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "查询暂不可用。");
    } finally { if (active.current === controller) setBusy(false); }
  };

  return <section className="flight-quotes journey-research" aria-label="航班参考报价">
    <h3>航班参考报价</h3>
    <p role="status">{state?.message ?? (error ? "暂时无法确认航班服务状态。" : "正在读取航班服务状态…")}</p>
    {state?.configured && (
      <ExpandableCard title="填写实际机场与出行日期" subtitle="3 位 IATA 代码 · 1–9 位成人报价">
        <form className="flight-form" onSubmit={event => void search(event)}>
          <label>出发机场/城市代码<input value={origin} onChange={event => setOrigin(event.target.value.toUpperCase())} pattern="[A-Z]{3}" maxLength={3} required autoCapitalize="characters" disabled={busy} /></label>
          <label>到达机场/城市代码<input value={destination} onChange={event => setDestination(event.target.value.toUpperCase())} pattern="[A-Z]{3}" maxLength={3} required autoCapitalize="characters" disabled={busy} /></label>
          <label>出发日期<input type="date" value={departure} onChange={event => setDeparture(event.target.value)} required disabled={busy} /></label>
          <label>返程日期（可选）<input type="date" value={returnDate} onChange={event => setReturnDate(event.target.value)} min={departure} disabled={busy} /></label>
          <label>成人数<input type="number" min={1} max={9} value={travelers} onChange={event => setTravelers(event.target.value)} required disabled={busy} /></label>
          <p>填写3位大写 IATA 代码；当前支持1–9位成人。报价为所填人数的查询总额，行李与税费明细须确认。</p>
          <button disabled={busy}>{busy ? "正在查询航班…" : "查询航班参考价"}</button>
        </form>
      </ExpandableCard>
    )}
    {state?.offers?.map(offer => <article className="flight-offer" key={offer.id}>
      <strong>{state.status === "test_data" ? "测试金额" : "参考总价"} {offer.quote.currency} {offer.quote.amount.toLocaleString("zh-CN")} · {offer.travelers} 位成人</strong>
      <p>{offer.quote.note}</p>{(() => {
        const safeUrl = safeHttpUrl(offer.quote.source_url);
        return safeUrl ? (
          <a href={safeUrl} target="_blank" rel="noopener noreferrer">Amadeus 来源说明 ↗</a>
        ) : (
          <span>Amadeus 参考来源</span>
        );
      })()}
      {state.fetched_at && <p>查询于 {new Date(state.fetched_at).toLocaleString("zh-CN")}</p>}
    </article>)}
    {error && <p role="alert" className="research-error">{error} <button onClick={() => setRefresh(value => value + 1)} disabled={busy}>重试状态检查</button></p>}
  </section>;
}
