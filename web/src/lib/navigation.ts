import type { GeoPoint } from "../types";

const valid = (geo: GeoPoint) => Number.isFinite(geo.longitude) && Number.isFinite(geo.latitude) && Math.abs(geo.longitude) <= 180 && Math.abs(geo.latitude) <= 90 && (geo.longitude !== 0 || geo.latitude !== 0);

export function placeNavigation(name: string, city: string, geo?: GeoPoint, coordinateSystem?: string): string {
  const params = new URLSearchParams({ callnative: "1", src: "travel-agent" });
  if (geo && coordinateSystem === "GCJ-02" && valid(geo)) {
    params.set("position", `${geo.longitude},${geo.latitude}`);
    params.set("name", name);
    params.set("coordinate", "gaode");
    return `https://uri.amap.com/marker?${params}`;
  }
  params.set("keyword", `${city} ${name}`);
  params.set("city", city);
  return `https://uri.amap.com/search?${params}`;
}

export function routeNavigation(from: { name: string; geo: GeoPoint; coordinateSystem: string }, to: { name: string; geo: GeoPoint; coordinateSystem: string }, mode: string): string | undefined {
  if (from.coordinateSystem !== "GCJ-02" || to.coordinateSystem !== "GCJ-02" || !valid(from.geo) || !valid(to.geo)) return undefined;
  const params = new URLSearchParams({ from: `${from.geo.longitude},${from.geo.latitude},${from.name}`, to: `${to.geo.longitude},${to.geo.latitude},${to.name}`, mode: /walk|步行/.test(mode) ? "walk" : /driv|taxi|驾车|出租/.test(mode) ? "car" : "bus", callnative: "1", src: "travel-agent" });
  return `https://uri.amap.com/navigation?${params}`;
}
