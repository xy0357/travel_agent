import { useEffect, useMemo, useRef, useState } from "react";
import type { GeoPoint } from "../types";
import { dayColor, type ItineraryMapEntry } from "../lib/mapGeometry";
import type { AMapInstance, AMapOverlay, AMapSdk } from "../lib/amapJs";

const DAY_COLORS = ["#2765c9", "#ca7138", "#8365a8", "#9a762f", "#3970a8", "#b44638"];

interface RouteLine {
  key: string;
  color: string;
  points: GeoPoint[];
  dashed?: boolean;
}

interface AmapJsMapProps {
  sdk: AMapSdk;
  center: GeoPoint;
  zoom: number;
  entries: ItineraryMapEntry[];
  routes: RouteLine[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onError: () => void;
  onViewChange: (center: GeoPoint, zoom: number) => void;
}

export function AmapJsMap({ sdk, center, zoom, entries, routes, selectedId, onSelect, onError, onViewChange }: AmapJsMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<AMapInstance | null>(null);
  const [ready, setReady] = useState(false);
  const callbacks = useRef({ onSelect, onError, onViewChange });
  callbacks.current = { onSelect, onError, onViewChange };
  const overlays = useMemo(() => ({ entries, routes }), [entries, routes]);

  useEffect(() => {
    if (!containerRef.current) return;
    setReady(false);
    let map: AMapInstance;
    try {
      map = new sdk.Map(containerRef.current, {
        viewMode: "2D",
        zoom,
        center: [center.longitude, center.latitude],
        resizeEnable: true,
        mapStyle: "amap://styles/normal",
      });
    } catch {
      callbacks.current.onError();
      return;
    }
    mapRef.current = map;
    const completed = () => setReady(true);
    map.on("complete", completed);
    const syncView = () => {
      const mapCenter = map.getCenter();
      callbacks.current.onViewChange({ longitude: mapCenter.getLng(), latitude: mapCenter.getLat() }, map.getZoom());
    };
    map.on("moveend", syncView);
    map.on("zoomend", syncView);
    const resizeObserver = new ResizeObserver(() => map.resize());
    resizeObserver.observe(containerRef.current);
    return () => {
      resizeObserver.disconnect();
      map.off("moveend", syncView);
      map.off("zoomend", syncView);
      map.off("complete", completed);
      mapRef.current = null;
      map.destroy();
    };
  }, [sdk]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const currentCenter = map.getCenter();
    if (Math.abs(currentCenter.getLng() - center.longitude) > 0.000001 || Math.abs(currentCenter.getLat() - center.latitude) > 0.000001 || map.getZoom() !== zoom) {
      map.setZoomAndCenter(zoom, [center.longitude, center.latitude]);
    }
  }, [center.latitude, center.longitude, zoom]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const active: AMapOverlay[] = [];
    for (const route of overlays.routes) {
      active.push(new sdk.Polyline({
        path: route.points.map((point) => [point.longitude, point.latitude]),
        strokeColor: route.color,
        strokeWeight: route.dashed ? 3 : 5,
        strokeOpacity: route.dashed ? 0.65 : 0.9,
        strokeStyle: route.dashed ? "dashed" : "solid",
        lineJoin: "round",
        lineCap: "round",
      }));
    }
    for (const entry of overlays.entries) {
      if (!entry.geo) continue;
      const marker = new sdk.Marker({
        position: [entry.geo.longitude, entry.geo.latitude],
        offset: new sdk.Pixel(-15, -18),
        title: `${entry.dayLabel}，第 ${entry.order} 站：${entry.title}`,
        content: `<div class="amap-itinerary-marker${entry.id === selectedId ? " is-selected" : ""}" style="--marker-color:${dayColor(entry.dayIndex)}">${entry.order}</div>`,
        clickable: true,
      });
      marker.on("click", () => callbacks.current.onSelect(entry.id));
      active.push(marker);
    }
    if (active.length) map.add(active);
    return () => {
      if (!active.length) return;
      try {
        map.remove(active);
      } catch {
        // AMap can throw while React is tearing down overlays during a map destroy.
      }
    };
  }, [overlays, sdk, selectedId]);

  return <><div ref={containerRef} className="amap-js-viewport" aria-label="高德交互地图" aria-busy={!ready} data-amap-ready={ready ? "true" : "false"} />{!ready && <p className="osm-map-network-note" role="status">地图底图加载中，地点与路线资料仍可查看。</p>}</>;
}
