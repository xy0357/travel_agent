import manifest from "../data/scenery-photos.json" with { type: "json" };

export interface SceneryPhoto {
  id: string;
  label: string;
  city: string;
  days: number;
  detail: string;
  author: string;
  license: string;
  licenseUrl: string;
  source: string;
  wide?: boolean;
}

const STORAGE_KEY = "travel-scenery-last";
let initialScenery: SceneryPhoto[] | undefined;

export function selectScenery(previousIds: readonly string[] = [], random: () => number = Math.random): SceneryPhoto[] {
  const shuffle = (items: SceneryPhoto[]) => {
    for (let index = items.length - 1; index > 0; index -= 1) {
      const target = Math.floor(random() * (index + 1));
      [items[index], items[target]] = [items[target], items[index]];
    }
    return items;
  };
  const previous = new Set(previousIds);
  return [
    ...shuffle(inspirationPhotos.filter((photo) => !previous.has(photo.id))),
    ...shuffle(inspirationPhotos.filter((photo) => previous.has(photo.id))),
  ].slice(0, 5);
}

export function getInitialScenery(): SceneryPhoto[] {
  if (initialScenery) return initialScenery;
  let previousIds: string[] = [];
  try {
    const stored: unknown = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "[]");
    if (Array.isArray(stored)) previousIds = stored.filter((id): id is string => typeof id === "string");
  } catch {
    // Storage restrictions only affect avoiding repeats across page reloads.
  }
  initialScenery = selectScenery(previousIds);
  return initialScenery;
}

export function rememberScenery(photos: readonly SceneryPhoto[]): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(photos.map((photo) => photo.id)));
  } catch {
    // Rotation still works in this page when browser storage is unavailable.
  }
}

export const sceneryImage = (photo: SceneryPhoto, width: 640 | 1280 = 640) => `/images/destinations/${photo.id}-${photo.wide ? width : 640}.webp`;
export const sceneryCredit = (photo: SceneryPhoto) => `/images/destinations/credits.html#${photo.id}`;
export const findDestinationScenery = (destination: string) => sceneryPhotos.find((photo) => destination.includes(photo.city));
export const sceneryPrompt = (photo: SceneryPhoto) => `想去${photo.city}玩${photo.days}天，想看看${photo.label.split(" · ")[1]}，喜欢${photo.detail.split(" · ").join("和")}。请帮我规划每天的安排与交通，按实际同行人数分项估算费用；人数和日期还没确定，请标明需要补充的信息。开放时间、路线和票价请用真实来源核验。`;

export const sceneryPhotos: readonly SceneryPhoto[] = manifest.photos;

const inspirationPhotos = sceneryPhotos.filter(photo => !["terracotta", "huangshan-valley"].includes(photo.id));

export const catalogCoverPhotos = ["five-flower-lake", "tianzi-mountain", "erhai-shore"].flatMap(id =>
  sceneryPhotos.filter(photo => photo.id === id),
);

export function catalogInspiration(photos: readonly SceneryPhoto[]): SceneryPhoto[] {
  const coverIds = new Set(catalogCoverPhotos.map(photo => photo.id));
  const choices = new Map<string, SceneryPhoto>();
  const eligibleIds = new Set(inspirationPhotos.map(photo => photo.id));
  for (const photo of [...photos, ...inspirationPhotos]) {
    if (!coverIds.has(photo.id) && eligibleIds.has(photo.id)) choices.set(photo.id, photo);
    if (choices.size === 3) break;
  }
  return [...choices.values()];
}
