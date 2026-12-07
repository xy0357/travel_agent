import type { GeoPoint, Itinerary, TransportLeg } from "../types";

export const DAY_COLORS = ["#2765c9", "#ca7138", "#8365a8", "#9a762f", "#3970a8", "#b44638"];

export function dayColor(dayIndex: number): string {
  return DAY_COLORS[Math.max(0, dayIndex) % DAY_COLORS.length];
}

interface DayConnectorSegment {
  key: string;
  dayIndex: number;
  color: string;
  points: GeoPoint[];
  coordinateSystem?: "GCJ-02" | "WGS84";
  verified: boolean;
  label: string;
  midpoint: GeoPoint;
}

const OSM_TILE_SIZE = 256;
const MAX_MERCATOR_LATITUDE = 85.05112878;

export interface ItineraryMapEntry {
  id: string;
  dayIndex: number;
  dayDate: string;
  dayLabel: string;
  order: number;
  title: string;
  start?: string;
  location?: string;
  description: string;
  geo?: GeoPoint;
  coordinateSystem?: "GCJ-02" | "WGS84";
}

export interface WorldPoint {
  x: number;
  y: number;
}

interface VisibleTile {
  key: string;
  url: string;
  left: number;
  top: number;
}

export function itineraryMapEntries(itinerary: Itinerary): ItineraryMapEntry[] {
  if (itinerary.mapPlaces?.length) {
    const mapped = itinerary.mapPlaces.flatMap((place) => place.dayIndexes.map((dayIndex) => ({ id: `${place.id}-${dayIndex}`, dayIndex, dayDate: itinerary.days[dayIndex]?.date ?? "", dayLabel: `第 ${dayIndex + 1} 天`, order: 0, title: place.name, description: "工具核验的地点", geo: place.geo, coordinateSystem: place.coordinateSystem })));
    const entries: ItineraryMapEntry[] = [...mapped, ...(itinerary.mapPending ?? []).map((name, index) => ({ id: `pending-${index}`, dayIndex: itinerary.days.findIndex((day) => day.items.some((item) => item.title.includes(name))), dayDate: "", dayLabel: "待定位", order: 0, title: name, description: "地点尚未核验" }))];
    return entries.map((entry, index) => ({ ...entry, order: index + 1 }));
  }
  return itinerary.days.flatMap((day, dayIndex) =>
    day.items.map((item, itemIndex) => ({
      id: `${day.date}-${dayIndex}-${itemIndex}`,
      dayIndex,
      dayDate: day.date,
      dayLabel: day.label || `第 ${dayIndex + 1} 天`,
      order: itemIndex + 1,
      title: item.title,
      start: item.start,
      location: item.location,
      description: item.description,
      geo: item.geo,
    })),
  );
}

export function isValidGeo(point: GeoPoint | undefined): point is GeoPoint {
  return Boolean(
    point &&
    Number.isFinite(point.latitude) &&
    Number.isFinite(point.longitude) &&
    point.latitude >= -90 && point.latitude <= 90 &&
    point.longitude >= -180 && point.longitude <= 180 &&
    (point.latitude !== 0 || point.longitude !== 0),
  );
}

export function parseRouteGeometry(value: unknown): GeoPoint[] | undefined {
  if (typeof value !== "string") return undefined;
  const points = value.split(";").flatMap((pair) => {
    const [rawLongitude, rawLatitude, ...extra] = pair.split(",");
    if (extra.length || rawLongitude === undefined || rawLatitude === undefined) return [];
    const point = { longitude: Number(rawLongitude), latitude: Number(rawLatitude) };
    return isValidGeo(point) ? [point] : [];
  });
  return points.length >= 2 ? points : undefined;
}

export function coordinateToWorld(point: GeoPoint, zoom: number): WorldPoint {
  const scale = OSM_TILE_SIZE * 2 ** zoom;
  const latitude = Math.max(-MAX_MERCATOR_LATITUDE, Math.min(MAX_MERCATOR_LATITUDE, point.latitude));
  const sin = Math.sin((latitude * Math.PI) / 180);
  return {
    x: ((point.longitude + 180) / 360) * scale,
    y: (0.5 - Math.log((1 + sin) / (1 - sin)) / (4 * Math.PI)) * scale,
  };
}

export function worldToCoordinate(point: WorldPoint, zoom: number): GeoPoint {
  const scale = OSM_TILE_SIZE * 2 ** zoom;
  const longitude = (point.x / scale) * 360 - 180;
  const n = Math.PI - (2 * Math.PI * point.y) / scale;
  const latitude = (180 / Math.PI) * Math.atan(Math.sinh(n));
  return { latitude, longitude };
}

export function fitCoordinateView(
  coordinates: GeoPoint[],
  width: number,
  height: number,
  padding = 72,
): { center: GeoPoint; zoom: number } | null {
  if (!coordinates.length) return null;
  const world = coordinates.map((coordinate) => coordinateToWorld(coordinate, 0));
  const xs = world.map(({ x }) => x);
  const ys = world.map(({ y }) => y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const center = worldToCoordinate({ x: (minX + maxX) / 2, y: (minY + maxY) / 2 }, 0);
  if (width <= padding * 2 || height <= padding * 2) return { center, zoom: 12 };
  const usableWidth = width - padding * 2;
  const usableHeight = height - padding * 2;
  const scaleX = usableWidth / Math.max(maxX - minX, 1e-6);
  const scaleY = usableHeight / Math.max(maxY - minY, 1e-6);
  const zoom = Math.floor(Math.log2(Math.min(scaleX, scaleY)));
  return { center, zoom: Math.max(3, Math.min(17, zoom)) };
}

export function visibleOsmTiles(
  center: GeoPoint,
  zoom: number,
  width: number,
  height: number,
): VisibleTile[] {
  if (width <= 0 || height <= 0) return [];
  const safeZoom = Math.max(0, Math.min(19, Math.floor(zoom)));
  const centerWorld = coordinateToWorld(center, safeZoom);
  const leftWorld = centerWorld.x - width / 2;
  const topWorld = centerWorld.y - height / 2;
  const xStart = Math.floor(leftWorld / OSM_TILE_SIZE);
  const xEnd = Math.floor((leftWorld + width) / OSM_TILE_SIZE);
  const yStart = Math.max(0, Math.floor(topWorld / OSM_TILE_SIZE));
  const yEnd = Math.min(2 ** safeZoom - 1, Math.floor((topWorld + height) / OSM_TILE_SIZE));
  const tiles: VisibleTile[] = [];

  for (let tileY = yStart; tileY <= yEnd; tileY += 1) {
    for (let rawX = xStart; rawX <= xEnd; rawX += 1) {
      const tileX = ((rawX % 2 ** safeZoom) + 2 ** safeZoom) % 2 ** safeZoom;
      const y = tileY * OSM_TILE_SIZE;
      tiles.push({
        key: `${safeZoom}/${tileX}/${tileY}`,
        url: `https://tile.openstreetmap.org/${safeZoom}/${tileX}/${tileY}.png`,
        left: rawX * OSM_TILE_SIZE - centerWorld.x + width / 2,
        top: y - centerWorld.y + height / 2,
      });
    }
  }

  return tiles;
}


/** Approximate GCJ-02 inversion for the WGS84 fallback basemap only. */
export function gcj02ToWgs84(point: GeoPoint): GeoPoint {
  const { longitude: lng, latitude: lat } = point;
  if (lng < 72.004 || lng > 137.8347 || lat < .8293 || lat > 55.8271) return point;
  const x = lng - 105, y = lat - 35, pi = Math.PI;
  const common = (20 * Math.sin(6 * x * pi) + 20 * Math.sin(2 * x * pi)) * 2 / 3;
  let dLat = -100 + 2 * x + 3 * y + .2 * y * y + .1 * x * y + .2 * Math.sqrt(Math.abs(x)) + common;
  dLat += (20 * Math.sin(y * pi) + 40 * Math.sin(y / 3 * pi)) * 2 / 3;
  dLat += (160 * Math.sin(y / 12 * pi) + 320 * Math.sin(y * pi / 30)) * 2 / 3;
  let dLng = 300 + x + 2 * y + .1 * x * x + .1 * x * y + .1 * Math.sqrt(Math.abs(x)) + common;
  dLng += (20 * Math.sin(x * pi) + 40 * Math.sin(x / 3 * pi)) * 2 / 3;
  dLng += (150 * Math.sin(x / 12 * pi) + 300 * Math.sin(x / 30 * pi)) * 2 / 3;
  const rad = lat / 180 * pi;
  const magic = 1 - .006693421622965943 * Math.sin(rad) ** 2;
  dLat = dLat * 180 / ((6378245 * (1 - .006693421622965943) / (magic * Math.sqrt(magic))) * pi);
  dLng = dLng * 180 / (6378245 / Math.sqrt(magic) * Math.cos(rad) * pi);
  return { longitude: lng - dLng, latitude: lat - dLat };
}

export function haversineMeters(a: GeoPoint, b: GeoPoint): number {
  const rad = Math.PI / 180;
  const dLat = (b.latitude - a.latitude) * rad;
  const dLng = (b.longitude - a.longitude) * rad;
  const s =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(a.latitude * rad) * Math.cos(b.latitude * rad) * Math.sin(dLng / 2) ** 2;
  return Math.max(0, Math.round(2 * 6_371_000 * Math.asin(Math.min(1, Math.sqrt(s)))));
}

export function formatDistanceMeters(meters: number): string {
  const m = Math.max(0, Math.round(meters));
  if (m < 1000) return `${m}m`;
  return `${(m / 1000).toFixed(1)}km`;
}

function formatVerifiedLegLabel(leg: TransportLeg): string {
  const mode = String(leg.mode || "").toLowerCase();
  const modeLabel =
    mode.includes("walk") || leg.mode.includes("步行")
      ? "步行"
      : mode.includes("drive") || mode.includes("car") || leg.mode.includes("驾车") || leg.mode.includes("打车")
        ? "驾车"
        : mode.includes("rail") || leg.mode.includes("高铁") || leg.mode.includes("动车")
          ? "高铁"
          : "公交/地铁";
  return leg.duration?.trim() ? `${modeLabel} ${leg.duration.trim()}` : modeLabel;
}

export function buildDayConnectorSegments(
  entries: ItineraryMapEntry[],
  transport: TransportLeg[],
  dayFilter: number | null,
): DayConnectorSegment[] {
  const verified: DayConnectorSegment[] = [];
  const verifiedCountByDay = new Map<number, number>();

  transport.forEach((leg, index) => {
    const legDay = leg.dayIndex ?? 0;
    if (dayFilter !== null && legDay !== dayFilter) return;
    const pts = (leg.routeGeometry ?? []).filter(isValidGeo);
    if (pts.length < 2) return;
    verifiedCountByDay.set(legDay, (verifiedCountByDay.get(legDay) ?? 0) + 1);
    verified.push({
      key: `verified-${index}`,
      dayIndex: legDay,
      color: dayColor(legDay),
      points: pts,
      coordinateSystem: leg.coordinateSystem,
      verified: true,
      label: formatVerifiedLegLabel(leg),
      midpoint: pts[Math.floor(pts.length / 2)],
    });
  });

  const locatedByDay = new Map<number, ItineraryMapEntry[]>();
  for (const entry of entries) {
    if (entry.dayIndex < 0 || !isValidGeo(entry.geo)) continue;
    if (dayFilter !== null && entry.dayIndex !== dayFilter) continue;
    const bucket = locatedByDay.get(entry.dayIndex) ?? [];
    bucket.push(entry);
    locatedByDay.set(entry.dayIndex, bucket);
  }

  const estimated: DayConnectorSegment[] = [];
  for (const [dayIndex, dayEntries] of locatedByDay.entries()) {
    if (dayEntries.length < 2) continue;
    const existingVerified = verifiedCountByDay.get(dayIndex) ?? 0;
    if (existingVerified >= dayEntries.length - 1) continue;
    for (let i = 0; i < dayEntries.length - 1; i += 1) {
      const prev = dayEntries[i];
      const curr = dayEntries[i + 1];
      if (!prev.geo || !curr.geo) continue;
      const dist = haversineMeters(prev.geo, curr.geo);
      if (dist < 40) continue;
      const alreadyCovered = verified.some(
        (seg) =>
          seg.dayIndex === dayIndex &&
          seg.points.length >= 2 &&
          haversineMeters(seg.points[0], prev.geo!) < 250 &&
          haversineMeters(seg.points[seg.points.length - 1], curr.geo!) < 250,
      );
      if (alreadyCovered) continue;
      estimated.push({
        key: `est-${dayIndex}-${i}`,
        dayIndex,
        color: dayColor(dayIndex),
        points: [prev.geo, curr.geo],
        coordinateSystem: prev.coordinateSystem ?? curr.coordinateSystem,
        verified: false,
        label: `约 ${formatDistanceMeters(dist)}`,
        midpoint: {
          latitude: (prev.geo.latitude + curr.geo.latitude) / 2,
          longitude: (prev.geo.longitude + curr.geo.longitude) / 2,
        },
      });
    }
  }

  return [...estimated, ...verified];
}

export function nextStopInfo(
  entries: ItineraryMapEntry[],
  selectedId: string | null,
): { nextEntry: ItineraryMapEntry; distanceMeters: number | null } | null {
  if (!selectedId) return null;
  const idx = entries.findIndex((e) => e.id === selectedId);
  if (idx < 0) return null;
  const current = entries[idx];
  const nextEntry = entries.slice(idx + 1).find((e) => e.dayIndex === current.dayIndex);
  if (!nextEntry) return null;
  const distanceMeters =
    isValidGeo(current.geo) && isValidGeo(nextEntry.geo)
      ? haversineMeters(current.geo, nextEntry.geo)
      : null;
  return { nextEntry, distanceMeters };
}
