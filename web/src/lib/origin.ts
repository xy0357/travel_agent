import regionData from "../data/china-regions.json" with { type: "json" };

export interface DomesticCity {
  code: string;
  name: string;
}

export interface DomesticProvince {
  code: string;
  name: string;
  cities: readonly DomesticCity[];
}

export interface OriginSelection {
  provinceCode: string;
  cityCode: string;
}

export const chinaRegions: readonly DomesticProvince[] = regionData;
const STORAGE_KEY = "travel-origin-v1";
const cityAliases = [...new Set(
  chinaRegions.flatMap((region) => region.cities.flatMap((city) => [city.name, city.name.replace(/市$/, "")])),
)];

export function resolveOrigin(selection: OriginSelection | null): { province: DomesticProvince; city: DomesticCity } | null {
  const province = chinaRegions.find((region) => region.code === selection?.provinceCode);
  const city = province?.cities.find((item) => item.code === selection?.cityCode);
  return province && city ? { province, city } : null;
}

export function readOrigin(): OriginSelection | null {
  try {
    const value: unknown = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "null");
    if (!value || typeof value !== "object") return null;
    const selection = value as Partial<OriginSelection>;
    if (typeof selection.provinceCode !== "string" || typeof selection.cityCode !== "string") return null;
    const complete = { provinceCode: selection.provinceCode, cityCode: selection.cityCode };
    return resolveOrigin(complete) ? complete : null;
  } catch {
    return null;
  }
}

export function rememberOrigin(selection: OriginSelection | null): void {
  try {
    if (resolveOrigin(selection)) window.localStorage.setItem(STORAGE_KEY, JSON.stringify(selection));
    else window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // A blocked storage permission only disables remembering the next visit.
  }
}

export function withOrigin(query: string, selection: OriginSelection | null): string {
  const content = query.trim();
  const origin = resolveOrigin(selection);
  const routeOrigin = content.match(/(?:从|由)([^\n，。！？]{1,30}?)(?:出发|去|到|前往)/)?.[1];
  const temporalOrigin = /^(?:周[一二三四五六日天末]|星期|(?:本|这|下|上)(?:个)?(?:周|月|年)|今[天早晚年]|明[天早晚年]|后[天年]|昨[天晚]|去年|春节|国庆|元旦|清明|五一|中秋|端午|\d)/;
  const explicitDeparture = /出发地\s*[：:]/.test(content) || Boolean(routeOrigin && !temporalOrigin.test(routeOrigin))
    || cityAliases.some((name) => content.includes(`${name}出发`) || content.includes(`从${name}到`) || content.includes(`由${name}到`));
  if (!content || !origin || explicitDeparture) return content;
  const label = origin.province.name === origin.city.name ? origin.city.name : `${origin.province.name} / ${origin.city.name}`;
  return `出发地：${label}\n\n${content}`;
}

export function displayTravelRequest(query: string): string {
  const match = /^出发地：([^\r\n]+)\r?\n\r?\n([\s\S]+)$/.exec(query);
  if (!match) return query;
  const [, label, content] = match;
  const generated = chinaRegions.some(province => province.cities.some(city =>
    label === (province.name === city.name ? city.name : `${province.name} / ${city.name}`),
  ));
  return generated ? content : query;
}
