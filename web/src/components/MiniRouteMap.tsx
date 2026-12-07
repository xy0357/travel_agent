import { MapPin, Maximize2 } from "lucide-react";
import { useMemo, useState } from "react";
import {
  buildDayConnectorSegments,
  coordinateToWorld,
  dayColor,
  fitCoordinateView,
  isValidGeo,
  itineraryMapEntries,
} from "../lib/mapGeometry";
import type { Itinerary } from "../types";

export function MiniRouteMap({
  itinerary,
  onOpenMap,
}: {
  itinerary: Itinerary;
  onOpenMap: (entryId?: string) => void;
}) {
  const [dayFilter, setDayFilter] = useState<number | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const width = 340;
  const height = 152;

  const allEntries = useMemo(() => itineraryMapEntries(itinerary), [itinerary]);
  const locatedEntries = useMemo(
    () =>
      allEntries.filter(
        (e) => isValidGeo(e.geo) && (dayFilter === null || e.dayIndex === dayFilter),
      ),
    [allEntries, dayFilter],
  );

  const segments = useMemo(
    () => buildDayConnectorSegments(allEntries, itinerary.transport, dayFilter),
    [allEntries, itinerary.transport, dayFilter],
  );

  const view = useMemo(() => {
    const coords = [
      ...locatedEntries.flatMap((e) => (e.geo ? [e.geo] : [])),
      ...segments.flatMap((s) => s.points),
    ];
    return fitCoordinateView(coords, width, height, 28);
  }, [locatedEntries, segments]);

  if (locatedEntries.length === 0 || !view) {
    return null;
  }

  const centerWorld = coordinateToWorld(view.center, view.zoom);
  const project = (pt: { latitude: number; longitude: number }) => {
    const w = coordinateToWorld(pt, view.zoom);
    return {
      x: width / 2 + w.x - centerWorld.x,
      y: height / 2 + w.y - centerWorld.y,
    };
  };

  const hoveredEntry = locatedEntries.find((e) => e.id === hoveredId);

  return (
    <section className="mini-route-map" aria-label="分日路线迷你预览">
      <div className="mini-route-head">
        <strong>
          <MapPin size={13} />
          分日路线动线 · {locatedEntries.length} 个点位
        </strong>
        <button
          type="button"
          className="mini-route-expand"
          onClick={() => onOpenMap(locatedEntries[0]?.id)}
        >
          <Maximize2 size={11} />
          展开完整地图
        </button>
      </div>

      {itinerary.days.length > 1 && (
        <div className="mini-route-days" role="group" aria-label="迷你地图按天筛选">
          <button
            type="button"
            className={dayFilter === null ? "active" : ""}
            onClick={() => setDayFilter(null)}
          >
            全部
          </button>
          {itinerary.days.map((_, idx) => (
            <button
              key={idx}
              type="button"
              className={dayFilter === idx ? "active" : ""}
              style={{ "--day-dot": dayColor(idx) } as React.CSSProperties}
              onClick={() => setDayFilter(idx)}
            >
              <span className="mini-day-swatch" />
              D{idx + 1}
            </button>
          ))}
        </div>
      )}

      <div className="mini-route-canvas-wrap">
        <svg
          className="mini-route-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label="行程坐标路线简图"
        >
          {segments.map((seg) => {
            const pts = seg.points.map(project).map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
            return (
              <polyline
                key={seg.key}
                points={pts}
                fill="none"
                stroke={seg.color}
                strokeWidth={seg.verified ? 2.6 : 1.8}
                strokeDasharray={seg.verified ? undefined : "4 4"}
                strokeLinecap="round"
                strokeLinejoin="round"
                opacity={seg.verified ? 0.92 : 0.65}
              />
            );
          })}

          {locatedEntries.map((entry) => {
            const pos = project(entry.geo!);
            const isHot = hoveredId === entry.id;
            const color = dayColor(entry.dayIndex);
            return (
              <g
                key={entry.id}
                className="mini-route-pin"
                transform={`translate(${pos.x.toFixed(1)}, ${pos.y.toFixed(1)})`}
                onMouseEnter={() => setHoveredId(entry.id)}
                onMouseLeave={() => setHoveredId((cur) => (cur === entry.id ? null : cur))}
                onClick={() => onOpenMap(entry.id)}
                role="button"
                tabIndex={0}
                aria-label={`查看第 ${entry.dayIndex + 1} 天第 ${entry.order} 站：${entry.title}`}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onOpenMap(entry.id);
                  }
                }}
              >
                <circle
                  r={isHot ? 11 : 8.5}
                  fill={color}
                  stroke="#ffffff"
                  strokeWidth={2}
                />
                <text
                  textAnchor="middle"
                  dominantBaseline="central"
                  fontSize="9"
                  fontWeight="700"
                  fill="#ffffff"
                >
                  {entry.order}
                </text>
              </g>
            );
          })}
        </svg>
        {hoveredEntry && (
          <div className="mini-route-tooltip">
            第 {hoveredEntry.dayIndex + 1} 天 · {hoveredEntry.title}
          </div>
        )}
      </div>
    </section>
  );
}
