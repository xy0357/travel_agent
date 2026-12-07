import { useRef, useState, type FormEvent, type ReactNode } from "react";
import { ArrowRight, MapPin, Plus, Route, X } from "lucide-react";
import { tripPlanRequest, type TripPlanDraft } from "../../lib/tripPlan";

export function TripPlanForm({ draft, onDraftChange, canSubmit, onPlan, children }: {
  draft: TripPlanDraft;
  onDraftChange: (draft: TripPlanDraft) => void;
  canSubmit: boolean;
  onPlan: (request: string) => void;
  children: ReactNode;
}) {
  const [error, setError] = useState("");
  const focusStop = useRef<number | null>(null);
  const { origin, destination, start, end, stops } = draft;
  const update = (changes: Partial<TripPlanDraft>) => onDraftChange({ ...draft, ...changes });
  const updateStop = (index: number, changes: Partial<TripPlanDraft["stops"][number]>) =>
    update({ stops: stops.map((stop, position) => position === index ? { ...stop, ...changes } : stop) });

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canSubmit) return;
    if (!origin.trim() || !destination.trim() || stops.some(stop => !stop.name.trim())) {
      setError("请填写路线上的所有地点，或移除空白途经点。");
      return;
    }
    if (end && (!start || end < start)) {
      setError("请填写出发日期，结束日期须在出发当天或之后。");
      return;
    }
    setError("");
    onPlan(tripPlanRequest(draft));
  };

  return (
    <form className="composer trip-plan" onSubmit={submit} aria-label="旅行规划表单">
      <div className="trip-plan-fields">
        <fieldset className="trip-plan-route">
          <legend><Route size={17} aria-hidden="true" />旅行路线</legend>
          <div className="trip-plan-endpoints">
            <label className="trip-plan-place"><span>出发地</span><input name="origin" value={origin} onChange={event => update({ origin: event.target.value })} placeholder="从哪座城市出发" maxLength={60} required /></label>
            <ArrowRight className="trip-plan-direction" size={18} aria-hidden="true" />
            <label className="trip-plan-place trip-plan-destination"><span>最终目的地</span><input value={destination} onChange={event => update({ destination: event.target.value })} placeholder="想去哪里" maxLength={60} required /></label>
          </div>
          {stops.length > 0 && <p className="trip-plan-stop-hint">途经点按下方顺序，安排在出发地与最终目的地之间</p>}
          {stops.map((stop, index) => (
            <div className="trip-plan-stop" key={index}>
              <label>途经点 {index + 1}<input value={stop.name} onChange={event => updateStop(index, { name: event.target.value })} ref={input => {
                if (input && focusStop.current === index) {
                  focusStop.current = null;
                  input.focus();
                }
              }} placeholder="城市或车站" maxLength={60} required /></label>
              <label>安排<select value={stop.kind} onChange={event => updateStop(index, { kind: event.target.value === "中转" ? "中转" : "停留" })} aria-label={`途经点 ${index + 1} 的安排`}><option>停留</option><option>中转</option></select></label>
              <button type="button" className="icon-button" aria-label={`移除途经点 ${index + 1}`} onClick={() => update({ stops: stops.filter((_, position) => position !== index) })}><X size={17} /></button>
            </div>
          ))}
          <div className="trip-plan-options">
            <button type="button" disabled={stops.length >= 8} onClick={() => {
              focusStop.current = stops.length;
              update({ stops: [...stops, { name: "", kind: "停留" }] });
            }}><Plus size={16} />添加途经点</button>
            <label className="trip-plan-mode">
              <span>出行方式</span>
              <select
                aria-label="选择出行方式"
                value={draft.transportMode ?? "auto"}
                onChange={event => update({ transportMode: event.target.value as TripPlanDraft["transportMode"] })}
              >
                <option value="auto">自动判断</option>
                <option value="rail">高铁 / 公共交通</option>
                <option value="driving">自驾出行</option>
              </select>
            </label>
            <label><input type="checkbox" checked={draft.roundTrip} onChange={event => update({ roundTrip: event.target.checked })} />返回出发地</label>
          </div>
        </fieldset>
        <fieldset className="trip-plan-dates">
          <legend>时间与预算<span className="trip-plan-optional">可以稍后补充</span></legend>
          <div className="trip-plan-date-range">
            <label>出发日期<input type="date" value={start} onChange={event => update({ start: event.target.value })} /></label>
            <label>结束日期<input type="date" value={end} min={start || undefined} onChange={event => update({ end: event.target.value })} /></label>
          </div>
          <div className="trip-plan-party">
            <label>人数<input type="number" value={draft.travelers} onChange={event => update({ travelers: event.target.value })} min="1" max="99" placeholder="可选" /></label>
            <label>预算（元）<input type="number" aria-label="总预算（元）" value={draft.budget} onChange={event => update({ budget: event.target.value })} min="1" step="0.01" placeholder="可选" /></label>
          </div>
        </fieldset>
        <label className="trip-plan-preferences"><span>旅行偏好<span className="trip-plan-optional">让这趟旅行更合你心意</span></span><textarea value={draft.preferences} onChange={event => update({ preferences: event.target.value })} rows={2} maxLength={1500} placeholder="想看的风景、想吃的美食，或希望放慢一点的节奏…" /></label>
        {error && <p className="composer-error trip-plan-preferences" role="alert">{error}</p>}
      </div>
      <div className="trip-plan-note"><MapPin size={14} aria-hidden="true" />地点与路线会在规划中逐步核验</div>
      <div className="composer-toolbar">
        {children}
        <button type="submit" className="send-button" disabled={!canSubmit}>生成行程<ArrowRight size={16} /></button>
      </div>
    </form>
  );
}
