import { useEffect, useRef, useState } from "react";
import { CloudSun } from "lucide-react";
import type { Itinerary } from "../types";
import "./weather-query.css";

export function WeatherQuery({ itinerary, dayIndex, runId, onUpdated }: {
  itinerary: Itinerary;
  dayIndex: number;
  runId?: string | null;
  onUpdated?: (raw: unknown, runId: string) => void;
}) {
  const day = itinerary.days[dayIndex];
  const places = (itinerary.mapPlaces ?? []).filter(place => place.dayIndexes.includes(dayIndex));
  const [placeId, setPlaceId] = useState(day.weatherPlaceId ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const active = useRef<AbortController | null>(null);
  useEffect(() => {
    active.current?.abort();
    active.current = null;
    setBusy(false);
    setError("");
    setPlaceId(day.weatherPlaceId ?? "");
    return () => { active.current?.abort(); active.current = null; };
  }, [runId, itinerary, dayIndex, day.weatherPlaceId]);

  const cancel = () => {
    active.current?.abort();
    active.current = null;
    setBusy(false);
  };

  const query = async () => {
    if (!runId || !onUpdated || active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setBusy(true);
    setError("");
    const post = async (body: Record<string, unknown>) => {
      const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/research`, {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
        body: JSON.stringify(body),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.message || data.error?.message || "天气查询未完成，请稍后重试。");
      return data;
    };
    try {
      const current = await post({ action: "versions" });
      if (controller.signal.aborted || active.current !== controller) return;
      if (typeof current.revision !== "string" || !current.revision) throw new Error("未能读取当前行程版本，请刷新后重试。");
      const requestId = Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, "0")).join("");
      const selectedPlace = placeId || (places.length === 1 ? places[0].id : "");
      const result = await post({ action: "weather", day_index: dayIndex, date: day.date,
        ...(selectedPlace ? { place_id: selectedPlace } : {}), base_revision: current.revision, request_id: requestId });
      if (controller.signal.aborted || active.current !== controller) return;
      if (result.run_id !== runId || !result.itinerary || !result.applied) throw new Error("查询结果与当前行程不一致，请刷新后重试。");
      onUpdated(result.itinerary, runId);
    } catch (cause) {
      if (!controller.signal.aborted && active.current === controller) {
        setError(cause instanceof Error ? cause.message : "天气查询未完成，请稍后重试。");
      }
    } finally {
      if (active.current === controller) { active.current = null; setBusy(false); }
    }
  };

  const retrieved = day.weatherRetrievedAt && Number.isFinite(Date.parse(day.weatherRetrievedAt))
    ? new Date(day.weatherRetrievedAt).toLocaleString("zh-CN") : null;
  return <div className="day-weather-query" aria-label={`${day.date}天气`}>
    <p className="day-weather-summary"><CloudSun size={17} aria-hidden="true" /><span>{day.weatherPending ? "天气待查询，可自行查询" : day.weather}{!day.weatherPending && day.temperature !== "温度待确认" && !/°C|℃/.test(day.weather) ? ` · ${day.temperature}` : ""}</span></p>
    {retrieved && <small>天气资料获取于 {retrieved}{day.weatherPlaceId ? ` · ${places.find(place => place.id === day.weatherPlaceId)?.name ?? "所选地点"}` : ""}</small>}
    <div className="day-weather-controls">
      {places.length > 1 && <label><span>天气地点</span><select value={placeId} disabled={busy} onChange={event => setPlaceId(event.target.value)}><option value="">按本日地点查询</option>{places.map(place => <option value={place.id} key={place.id}>{place.name}</option>)}</select></label>}
      <button type="button" disabled={busy || !runId || !onUpdated} onClick={() => void query()}>{busy ? "正在查询天气…" : "查询天气"}</button>
      {busy && <button type="button" onClick={cancel}>取消查询</button>}
    </div>
    {busy && <p role="status" className="day-weather-status">正在核对 {day.date}{placeId ? ` · ${places.find(place => place.id === placeId)?.name ?? "所选地点"}` : ""} 的天气</p>}
    {error && <p role="alert" className="day-weather-error">{error}</p>}
    {!runId && <small>保存的行程载入后可查询天气。</small>}
  </div>;
}
