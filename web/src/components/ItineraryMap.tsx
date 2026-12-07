import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, PointerEvent } from "react";
import { Compass, MapPin, Minus, Plus, RotateCcw, Signpost } from "lucide-react";
import type { GeoPoint, Itinerary } from "../types";
import type { AddWishlistInput } from "../features/workbench/useWishlist";
import {
  buildDayConnectorSegments,
  coordinateToWorld,
  dayColor,
  fitCoordinateView,
  formatDistanceMeters,
  gcj02ToWgs84,
  itineraryMapEntries,
  isValidGeo,
  nextStopInfo,
  visibleOsmTiles,
  worldToCoordinate,
} from "../lib/mapGeometry";
import type { ItineraryMapEntry, WorldPoint } from "../lib/mapGeometry";
import { placeNavigation } from "../lib/navigation";
import { loadAmapJs } from "../lib/amapJs";
import type { AMapSdk } from "../lib/amapJs";
import { AmapJsMap } from "./AmapJsMap";
import { NearbyDrawer } from "./NearbyDrawer";
import { WayfindingCardDialog } from "./WayfindingCardDialog";
import { ExpandableCard } from "./motion";

const DAY_COLORS = ["#2765c9", "#ca7138", "#8365a8", "#9a762f", "#3970a8", "#b44638"];
const MIN_ZOOM = 3;
const MAX_ZOOM = 17;

function pointOnScreen(
  point: GeoPoint,
  center: GeoPoint,
  zoom: number,
  width: number,
  height: number,
) {
  const world = coordinateToWorld(point, zoom);
  const centerWorld = coordinateToWorld(center, zoom);
  return {
    x: width / 2 + world.x - centerWorld.x,
    y: height / 2 + world.y - centerWorld.y,
  };
}

export function ItineraryMap({
  itinerary,
  runId,
  onUpdated,
  livePreview = false,
  initialSelectedId = null,
  isOffline = false,
  onQuickEdit,
  onAddToWishlist,
}: {
  itinerary: Itinerary;
  runId?: string | null;
  onUpdated?: (raw: unknown, runId: string) => void;
  livePreview?: boolean;
  initialSelectedId?: string | null;
  isOffline?: boolean;
  onQuickEdit?: (prompt: string) => void;
  onAddToWishlist?: (input: AddWishlistInput) => void;
}) {
  const [baseLayer, setBaseLayer] = useState<"amap" | "osm">("amap");
  const [mapConfig, setMapConfig] = useState<{ js_available: boolean; js_api_key?: string | null; js_security_code?: string | null; preview_available: boolean; center: GeoPoint | null } | null>(null);
  const [amapSdk, setAmapSdk] = useState<AMapSdk | null>(null);
  const [amapJsFailed, setAmapJsFailed] = useState(false);
  const [previewFailed, setPreviewFailed] = useState(false);
  const [previewUrl, setPreviewUrl] = useState("");
  const [repairing, setRepairing] = useState(false);
  const [repairError, setRepairError] = useState("");
  const attempted = useRef<string | null>(null);
  const repairRequest = useRef<AbortController | null>(null);
  const repairGeneration = useRef(0);
  useEffect(() => {
    repairGeneration.current += 1;
    setRepairing(false);
    setRepairError("");
    return () => {
      repairGeneration.current += 1;
      attempted.current = null;
      repairRequest.current?.abort();
      repairRequest.current = null;
    };
  }, [runId]);
  const repairMap = async () => {
    if (isOffline || !runId || repairRequest.current) return;
    const requestRunId = runId;
    const generation = repairGeneration.current;
    const controller = new AbortController();
    repairRequest.current = controller;
    const isCurrent = () => !controller.signal.aborted && generation === repairGeneration.current;
    setRepairing(true); setRepairError("");
    try {
      const response = await fetch(`/api/runs/${encodeURIComponent(requestRunId)}/map`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}", signal: controller.signal });
      if (!response.ok) throw new Error("地点或路线暂未补全，可稍后重试。");
      const result = await response.json() as { itinerary: unknown };
      if (isCurrent()) onUpdated?.(result.itinerary, requestRunId);
    } catch (error) {
      if (isCurrent()) setRepairError(error instanceof Error ? error.message : "地图补全失败，请稍后重试。");
    } finally {
      if (repairRequest.current === controller) repairRequest.current = null;
      if (isCurrent()) setRepairing(false);
    }
  };
  useEffect(() => {
    let cancelled = false;
    setMapConfig(null);
    setPreviewUrl("");
    setPreviewFailed(false);
    setTileError(false);
    if (isOffline) {
      setMapConfig({ js_available: false, preview_available: false, center: null });
      return;
    }
    fetch(`/api/maps/config?destination=${encodeURIComponent(itinerary.destination)}`)
      .then((response) => response.ok ? response.json() : null)
      .then((value) => { if (!cancelled) setMapConfig(value); })
      .catch(() => { if (!cancelled) setMapConfig({ js_available: false, preview_available: false, center: null }); });
    return () => { cancelled = true; };
  }, [itinerary.destination, isOffline]);
  useEffect(() => {
    let cancelled = false;
    setAmapSdk(null);
    setAmapJsFailed(false);
    if (isOffline || baseLayer !== "amap" || !mapConfig?.js_api_key) return;
    void loadAmapJs(mapConfig.js_api_key, mapConfig.js_security_code)
      .then((sdk) => { if (!cancelled) setAmapSdk(sdk); })
      .catch(() => { if (!cancelled) setAmapJsFailed(true); });
    return () => { cancelled = true; };
  }, [isOffline, baseLayer, mapConfig?.js_api_key, mapConfig?.js_security_code]);
  useEffect(() => {
    if (!isOffline && runId && attempted.current !== runId && (!itinerary.mapPlaces?.length || !itinerary.transport.some((leg) => leg.routeGeometry?.length))) {
      attempted.current = runId;
      void repairMap();
    }
  }, [runId, isOffline]);
  const entries = useMemo(() => itineraryMapEntries(itinerary), [itinerary]);
  const [dayFilter, setDayFilter] = useState<number | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(initialSelectedId);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [nearbyOpen, setNearbyOpen] = useState(false);
  const [wayfindingOpen, setWayfindingOpen] = useState(false);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [view, setView] = useState<{ center: GeoPoint | null; zoom: number }>({ center: null, zoom: 12 });
  const [tileError, setTileError] = useState(false);
  const canvasRef = useRef<HTMLElement>(null);
  const osmViewportRef = useRef<HTMLDivElement | null>(null);
  const fittedViewKeyRef = useRef<string | null>(null);
  const entryButtonRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const dragRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    center: WorldPoint;
  } | null>(null);

  const filteredEntries = entries.filter((entry) => dayFilter === null || entry.dayIndex === dayFilter);
  const locatedEntries = filteredEntries.filter((entry) => isValidGeo(entry.geo));
  const requiredCoverage = itinerary.transportCoverage?.filter((leg) => leg.status !== "not_required") ?? [];
  const noRouteCount = itinerary.transportCoverage?.filter((leg) => leg.status === "not_required").length ?? 0;
  const connectorSegments = useMemo(
    () => buildDayConnectorSegments(entries, itinerary.transport, dayFilter),
    [entries, itinerary.transport, dayFilter],
  );
  const routeLines = useMemo(
    () =>
      connectorSegments.map((seg) => ({
        coordinateSystem: seg.coordinateSystem,
        key: seg.key,
        color: seg.color,
        points: seg.points,
        dashed: !seg.verified,
        label: seg.label,
        midpoint: seg.midpoint,
      })),
    [connectorSegments],
  );
  const coordinates = [
    ...locatedEntries.flatMap((entry) => entry.geo ? [entry.geo] : []),
    ...routeLines.flatMap((route) => route.points),
  ];
  const itineraryKey = `${entries.map((entry) => `${entry.id}:${entry.geo?.latitude ?? ""},${entry.geo?.longitude ?? ""}`).join("|")}:${routeLines.map((route) => route.points.map((point) => `${point.latitude},${point.longitude}`).join(";")).join("|")}`;
  const useAmapJs = baseLayer === "amap" && Boolean(amapSdk && mapConfig?.js_api_key) && !amapJsFailed;
  const useStaticAmap = baseLayer === "amap" && !useAmapJs && (!mapConfig?.js_api_key || amapJsFailed) && Boolean(mapConfig?.preview_available) && !previewFailed;

  useEffect(() => {
    setDayFilter((current) => current !== null && current >= itinerary.days.length ? null : current);
  }, [itinerary.days.length]);

  useEffect(() => {
    const viewport = canvasRef.current;
    if (!viewport) return;
    const updateSize = () => {
      const rect = viewport.getBoundingClientRect();
      setSize({ width: Math.round(rect.width), height: Math.round(rect.height) });
    };
    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(viewport);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    setSelectedId(initialSelectedId ?? null);
  }, [itineraryKey, dayFilter]);

  useEffect(() => {
    const fitKey = `${itineraryKey}::${dayFilter ?? "all"}::${mapConfig?.center?.latitude ?? ""},${mapConfig?.center?.longitude ?? ""}`;
    if (fittedViewKeyRef.current === fitKey) return;
    if (coordinates.length > 0 && (size.width <= 0 || size.height <= 0)) return;
    const fitted = fitCoordinateView(coordinates, size.width, size.height);
    setView(fitted ?? { center: mapConfig?.center ?? null, zoom: 11 });
    fittedViewKeyRef.current = fitKey;
  }, [itineraryKey, dayFilter, size.width, size.height, mapConfig?.center?.latitude, mapConfig?.center?.longitude]);

  useEffect(() => {
    if (!initialSelectedId) return;
    const match = entries.find((e) => e.id === initialSelectedId);
    if (match) {
      setSelectedId(match.id);
      if (isValidGeo(match.geo)) {
        setView((current) => ({ center: match.geo ?? current.center, zoom: Math.max(current.zoom, 14) }));
      }
    }
  }, [initialSelectedId]);

  useEffect(() => {
    if (!selectedId) {
      setNearbyOpen(false);
      return;
    }
    const targetBtn = entryButtonRefs.current[selectedId];
    targetBtn?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [selectedId]);

  useEffect(() => {
    if (isOffline || baseLayer !== "amap" || useAmapJs || (mapConfig?.js_api_key && !amapJsFailed) || !view.center || !mapConfig?.preview_available || size.width <= 0 || size.height <= 0) return;
    const params = new URLSearchParams({ lng: view.center.longitude.toFixed(6), lat: view.center.latitude.toFixed(6), zoom: String(view.zoom), width: String(Math.min(1024, size.width)), height: String(Math.min(1024, size.height)) });
    const timer = window.setTimeout(() => { setPreviewFailed(false); setPreviewUrl(`/api/maps/preview?${params}`); }, 450);
    return () => window.clearTimeout(timer);
  }, [isOffline, baseLayer, useAmapJs, mapConfig?.js_api_key, mapConfig?.preview_available, amapJsFailed, view.center?.latitude, view.center?.longitude, view.zoom, size.width, size.height]);

  const useOsmFallback = baseLayer === "osm" || (mapConfig !== null && !useAmapJs && !useStaticAmap);
  const centerIsGcj = Boolean(itinerary.mapPlaces?.some((place) => place.coordinateSystem === "GCJ-02")) || coordinates.length === 0;
  const displayCenter = view.center && useOsmFallback && centerIsGcj ? gcj02ToWgs84(view.center) : view.center;
  const tiles = displayCenter
    ? visibleOsmTiles(displayCenter, view.zoom, size.width, size.height)
    : [];

  const projectedRoutes = useMemo(() => {
    if (!view.center || size.width <= 0 || size.height <= 0) return [];
    return routeLines.map((route) => {
      const convert = (pt: GeoPoint) =>
        pointOnScreen(
          useOsmFallback && route.coordinateSystem === "GCJ-02" ? gcj02ToWgs84(pt) : pt,
          displayCenter!,
          view.zoom,
          size.width,
          size.height,
        );
      return {
        ...route,
        screenMidpoint: convert(route.midpoint),
        points: route.points.map(convert),
      };
    });
  }, [routeLines, size.height, size.width, view, useOsmFallback]);

  const resetView = () => {
    const fitted = fitCoordinateView(coordinates, size.width, size.height);
    if (fitted) setView(fitted);
  };

  const changeZoom = (delta: number) => {
    setView((current) => ({
      ...current,
      zoom: Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, current.zoom + delta)),
    }));
  };

  const selectEntry = (entry: ItineraryMapEntry) => {
    setSelectedId(entry.id);
    if (isValidGeo(entry.geo)) {
      setView((current) => ({ center: entry.geo ?? current.center, zoom: Math.max(current.zoom, 15) }));
    }
  };

  const onAmapViewChange = (center: GeoPoint, zoom: number) => {
    setView((current) => {
      if (Math.abs((current.center?.longitude ?? 0) - center.longitude) < 0.000001 && Math.abs((current.center?.latitude ?? 0) - center.latitude) < 0.000001 && current.zoom === zoom) return current;
      return { center, zoom };
    });
  };

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || (event.target as HTMLElement).closest("button, a")) return;
    if (!view.center) return;
    const center = coordinateToWorld(view.center, view.zoom);
    dragRef.current = { pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, center };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const center = worldToCoordinate({
      x: drag.center.x - (event.clientX - drag.startX),
      y: drag.center.y - (event.clientY - drag.startY),
    }, view.zoom);
    setView((current) => ({ ...current, center }));
  };

  const onPointerUp = (event: PointerEvent<HTMLDivElement>) => {
    if (dragRef.current?.pointerId !== event.pointerId) return;
    dragRef.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const wheelHandlerRef = useRef<(event: globalThis.WheelEvent) => void>(() => {});
  wheelHandlerRef.current = (event: globalThis.WheelEvent) => {
    if (!view.center || useAmapJs) return;
    event.preventDefault();
    changeZoom(event.deltaY < 0 ? 1 : -1);
  };

  useEffect(() => {
    const el = osmViewportRef.current;
    if (!el) return;
    const listener = (event: globalThis.WheelEvent) => wheelHandlerRef.current(event);
    el.addEventListener("wheel", listener, { passive: false });
    return () => el.removeEventListener("wheel", listener);
  }, []);

  return (
    <div className="itinerary-map-content">
      {!livePreview && <div className="map-repair-header">
      <div className="map-repair-bar" role="status">
        <span>{repairing ? "正在核验地点并补全必要路线…" : repairError || `${new Set(locatedEntries.map((entry) => entry.title)).size} 处独立地点已定位 · ${routeLines.length} 段路线可查看${requiredCoverage.length ? ` · 交通已核验 ${requiredCoverage.filter((leg) => leg.status === "verified").length}/${requiredCoverage.length} 段` : ""}${noRouteCount ? ` · ${noRouteCount} 段无需单独路线` : ""}`}</span>
        {runId && <button type="button" onClick={() => void repairMap()} disabled={repairing}>{repairing ? "补全中…" : "补全地图与路线"}</button>}
      </div>
      {requiredCoverage.some((leg) => leg.status !== "verified") && (
        <ExpandableCard
          className="map-coverage-pending"
          title="查看待补全交通"
          subtitle={`${requiredCoverage.filter((leg) => leg.status !== "verified").length} 段尚未核验`}
        >
          <ul>{requiredCoverage.filter((leg) => leg.status !== "verified").map((leg) => <li key={leg.id}>第{leg.dayIndex + 1}天 {leg.from} → {leg.to}：{leg.reason || "尚未核验"}</li>)}</ul>
        </ExpandableCard>
      )}
      </div>}
      <section ref={canvasRef} className="itinerary-map-canvas" aria-label="景点分布地图">
        {useAmapJs && view.center && amapSdk && <AmapJsMap
          sdk={amapSdk}
          center={view.center}
          zoom={view.zoom}
          entries={locatedEntries}
          routes={routeLines}
          selectedId={selectedId}
          onSelect={setSelectedId}
          onError={() => setAmapJsFailed(true)}
          onViewChange={onAmapViewChange}
        />}
        <div
          ref={osmViewportRef}
          className={`osm-map-viewport ${view.center ? "is-interactive" : ""}`}
          style={{ display: useAmapJs ? "none" : "block" }}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
          onDragStart={(event) => event.preventDefault()}
        >
          {view.center && (
            <>
              <div className="osm-map-tiles" aria-hidden="true">
                {mapConfig === null ? null : useStaticAmap ? (
                  previewUrl && <img className="amap-preview" src={previewUrl} alt="高德地图底图预览" draggable={false} onLoad={() => setPreviewFailed(false)} onError={() => setPreviewFailed(true)} />
                ) : isOffline ? null : tiles.map((tile) => (
                  <img
                    key={tile.key}
                    className="osm-map-tile"
                    src={tile.url}
                    alt=""
                    draggable={false}
                    style={{ left: tile.left, top: tile.top }}
                    onError={(event) => { event.currentTarget.hidden = true; setTileError(true); }}
                  />
                ))}
              </div>
              <svg className="osm-map-routes" viewBox={`0 0 ${size.width} ${size.height}`} aria-hidden="true">
                {projectedRoutes.map((route) => (
                  <g key={route.key}>
                    <polyline
                      className="osm-map-route-outline"
                      points={route.points.map((point) => `${point.x},${point.y}`).join(" ")}
                      strokeDasharray={route.dashed ? "6 6" : undefined}
                    />
                    <polyline
                      className="osm-map-route-line"
                      points={route.points.map((point) => `${point.x},${point.y}`).join(" ")}
                      strokeDasharray={route.dashed ? "6 6" : undefined}
                      style={{ stroke: route.color, opacity: route.dashed ? 0.72 : 0.94 }}
                    />
                  </g>
                ))}
              </svg>
              {!livePreview &&
                size.width > 0 &&
                projectedRoutes.map((route) => {
                  const pt = route.screenMidpoint;
                  if (pt.x < 16 || pt.x > size.width - 16 || pt.y < 16 || pt.y > size.height - 16) return null;
                  return (
                    <span
                      key={`${route.key}-pill`}
                      className={`osm-route-pill ${route.dashed ? "is-estimated" : ""}`}
                      style={{ left: pt.x, top: pt.y, borderColor: route.color }}
                    >
                      {route.label}
                    </span>
                  );
                })}
              {locatedEntries.map((entry) => {
                if (!entry.geo) return null;
                const point = pointOnScreen(useOsmFallback && entry.coordinateSystem === "GCJ-02" ? gcj02ToWgs84(entry.geo) : entry.geo, displayCenter!, view.zoom, size.width, size.height);
                if (point.x < -32 || point.x > size.width + 32 || point.y < -44 || point.y > size.height + 4) return null;
                const isActive = selectedId === entry.id || hoveredId === entry.id;
                return (
                  <button
                    key={entry.id}
                    type="button"
                    className={`osm-map-marker ${isActive ? "is-selected" : ""}`}
                    style={{ left: point.x, top: point.y, "--marker-color": dayColor(entry.dayIndex) } as CSSProperties}
                    aria-label={`${entry.dayLabel}，第 ${entry.order} 站：${entry.title}`}
                    aria-pressed={selectedId === entry.id}
                    onClick={(event) => { event.stopPropagation(); setSelectedId(entry.id); }}
                  >
                    <span>{entry.order}</span>
                  </button>
                );
              })}
            </>
          )}
        </div>

        {view.center && (
          <div className="osm-map-controls" aria-label="地图缩放控制">
            <button type="button" onClick={() => changeZoom(1)} disabled={view.zoom >= MAX_ZOOM} aria-label="放大地图" title="放大"><Plus size={18} /></button>
            <button type="button" onClick={() => changeZoom(-1)} disabled={view.zoom <= MIN_ZOOM} aria-label="缩小地图" title="缩小"><Minus size={18} /></button>
            <button type="button" onClick={resetView} aria-label="显示全部景点" title="显示全部景点"><RotateCcw size={15} /></button>
          </div>
        )}

        {!view.center && (
          <div className="osm-map-empty">
            <span className="osm-map-empty-mark" aria-hidden="true"><MapPin size={18} /></span>
            <h3>暂时没有可落点的坐标</h3>
            <p>行程里的景点尚未带有已确认经纬度。地图不会猜位置；可回到对话中请助手核实景点坐标后再查看。</p>
          </div>
        )}

        {(previewFailed || amapJsFailed) && baseLayer === "amap" && view.center && <p className="osm-map-network-note" role="status">高德地图暂不可用，已切换备用地图。<a href={`https://uri.amap.com/marker?position=${view.center.longitude},${view.center.latitude}&name=${encodeURIComponent(itinerary.destination)}&coordinate=gaode&callnative=0`} target="_blank" rel="noopener noreferrer">在高德打开</a></p>}
        {!livePreview && tileError && useOsmFallback && view.center && <p className="osm-map-network-note" role="status">地图底图暂不可用，请检查网络；景点清单和位置顺序仍可查看。</p>}
        <div className="osm-map-footer">
          {livePreview
            ? tileError && useOsmFallback && <span role="status">底图暂不可用</span>
            : <span>{routeLines.length ? "实线为已核验路线；不含实时导航或路况" : "暂无已核验路线几何，仅展示已确认点位"}</span>}
          <div className="map-footer-actions">
            {(mapConfig?.js_available || mapConfig?.preview_available) && <div className="map-layer-switch" role="group" aria-label="选择地图底图">
              <button type="button" aria-pressed={baseLayer === "amap"} onClick={() => { setPreviewFailed(false); setAmapJsFailed(false); setBaseLayer("amap"); }}>高德</button>
              <button type="button" aria-pressed={useOsmFallback} onClick={() => setBaseLayer("osm")}>OSM</button>
            </div>}
            {useOsmFallback ? <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">© OpenStreetMap contributors</a> : <a href="https://www.amap.com/" target="_blank" rel="noopener noreferrer">© 高德地图</a>}
          </div>
        </div>
      </section>

      <aside className="itinerary-map-sidebar" aria-label="行程景点列表">
        <div className="map-list-heading">
          <div><h3>{livePreview ? "已定位地点" : "行程点位"}</h3>{!livePreview && <span>{locatedEntries.length} / {filteredEntries.length} 个日程点位已定位</span>}</div>
        </div>
        {!livePreview && <div className="map-day-filters" role="group" aria-label="筛选行程日期">
          <button type="button" className={dayFilter === null ? "is-active" : ""} aria-pressed={dayFilter === null} onClick={() => setDayFilter(null)}>全部</button>
          {itinerary.days.map((day, index) => (
            <button key={`${day.date}-${index}`} type="button" className={dayFilter === index ? "is-active" : ""} aria-pressed={dayFilter === index} onClick={() => setDayFilter(index)}>
              第 {index + 1} 天
            </button>
          ))}
        </div>}
        <div className="map-entry-list">
          {filteredEntries.map((entry) => {
            const located = isValidGeo(entry.geo);
            return (
              <button
                key={entry.id}
                ref={(el) => {
                  entryButtonRefs.current[entry.id] = el;
                }}
                type="button"
                data-map-entry-id={entry.id}
                className={`map-entry ${selectedId === entry.id ? "is-selected" : ""} ${located ? "" : "is-unlocated"}`}
                onClick={() => selectEntry(entry)}
                onMouseEnter={() => setHoveredId(entry.id)}
                onMouseLeave={() => setHoveredId((cur) => (cur === entry.id ? null : cur))}
                aria-pressed={selectedId === entry.id}
              >
                <span className="map-entry-index" style={{ "--marker-color": dayColor(entry.dayIndex) } as CSSProperties}>{entry.order}</span>
                <span className="map-entry-copy">
                  <strong>{entry.title}</strong>
                  <small>{entry.start ? `${entry.start} · ` : ""}{entry.dayDate}{entry.location ? ` · ${entry.location}` : ""}</small>
                  {!located && <small className="map-entry-status">待定位 · 行程未提供坐标</small>}
                </span>
              </button>
            );
          })}
          {filteredEntries.length === 0 && <p className="map-list-empty">这一天还没有安排景点。</p>}
        </div>
        {!livePreview && selectedId && (() => {
          const entry = filteredEntries.find((item) => item.id === selectedId);
          if (!entry) return null;
          const nextStop = nextStopInfo(entries, entry.id);
          return (
            <div className="map-floating-card" role="region" aria-label={`站点详情：${entry.title}`}>
              <div className="map-floating-head">
                <span className="map-floating-day" style={{ backgroundColor: dayColor(entry.dayIndex) }}>
                  {entry.dayLabel} · #{entry.order}
                </span>
                {entry.start && <small>{entry.start}</small>}
              </div>
              <h4>{entry.title}</h4>
              {entry.location && <p className="map-floating-loc">{entry.location}</p>}
              {nextStop && (
                <p className="map-floating-next">
                  下一站：{nextStop.nextEntry.title}
                  {nextStop.distanceMeters !== null ? `（直线约 ${formatDistanceMeters(nextStop.distanceMeters)}）` : ""}
                </p>
              )}
              <div className="map-floating-actions">
                <button type="button" onClick={() => setNearbyOpen((v) => !v)}>
                  <Compass size={13} />
                  搜附近 1km
                </button>
                <button type="button" onClick={() => setWayfindingOpen(true)}>
                  <Signpost size={13} />
                  大字问路卡
                </button>
                <a
                  href={placeNavigation(entry.title, itinerary.destination, entry.geo, entry.coordinateSystem)}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  高德导航 ↗
                </a>
              </div>
              {nearbyOpen && (
                <NearbyDrawer
                  key={entry.id}
                  anchorTitle={entry.title}
                  anchorGeo={entry.geo}
                  destination={itinerary.destination}
                  dayIndex={Math.max(0, entry.dayIndex)}
                  isOffline={isOffline}
                  onInsertAfter={
                    onQuickEdit
                      ? (poi, dayIdx, afterTitle) =>
                          onQuickEdit(`@本地模型 在第${dayIdx + 1}天「${afterTitle}」后加上「${poi.name}」`)
                      : undefined
                  }
                  onAddToWishlist={onAddToWishlist}
                  onAskRednote={onQuickEdit}
                  onClose={() => setNearbyOpen(false)}
                />
              )}
            </div>
          );
        })()}
        {filteredEntries.some((entry) => !isValidGeo(entry.geo)) && (
          <p className="map-unlocated-note">待定位地点不会出现在地图或连线上。</p>
        )}
      </aside>
      {selectedId && (() => {
        const entry = filteredEntries.find((item) => item.id === selectedId);
        if (!entry) return null;
        return (
          <WayfindingCardDialog
            open={wayfindingOpen}
            item={{
              title: entry.title,
              location: entry.location,
              start: entry.start,
              geo: entry.geo,
              coordinateSystem: entry.coordinateSystem,
            }}
            destination={itinerary.destination}
            dayLabel={entry.dayLabel}
            onClose={() => setWayfindingOpen(false)}
          />
        );
      })()}
    </div>
  );
}
