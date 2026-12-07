import type { Itinerary } from "../types";

export type ItineraryPatchPayload = {
  title?: string;
  item_updates?: Array<{ day_index: number; item_index: number; tips: string }>;
};

const TITLE_FIELD = "title";
const itemFieldKey = (dayIndex: number, itemIndex: number) => `item:${dayIndex}:${itemIndex}`;

function extractPatchFieldBaselines(
  itinerary: Itinerary,
  patch: ItineraryPatchPayload,
): Map<string, string> {
  const baselines = new Map<string, string>();
  if (patch.title !== undefined) {
    baselines.set(TITLE_FIELD, itinerary.title);
  }
  for (const update of patch.item_updates ?? []) {
    const desc = itinerary.days[update.day_index]?.items[update.item_index]?.description;
    if (desc !== undefined) {
      baselines.set(itemFieldKey(update.day_index, update.item_index), desc);
    }
  }
  return baselines;
}

function rollbackPatchFields(
  itinerary: Itinerary,
  rollbackKeys: Set<string>,
  baselines: Map<string, string>,
): Itinerary {
  let nextTitle = itinerary.title;
  if (rollbackKeys.has(TITLE_FIELD) && baselines.has(TITLE_FIELD)) {
    nextTitle = baselines.get(TITLE_FIELD) ?? itinerary.title;
  }

  const dayUpdates = new Map<number, Map<number, string>>();
  for (const key of rollbackKeys) {
    if (!key.startsWith("item:")) continue;
    const [, rawDay, rawItem] = key.split(":");
    const dayIndex = Number(rawDay);
    const itemIndex = Number(rawItem);
    const prevDesc = baselines.get(key);
    if (!Number.isInteger(dayIndex) || !Number.isInteger(itemIndex) || prevDesc === undefined) continue;
    let itemsMap = dayUpdates.get(dayIndex);
    if (!itemsMap) {
      itemsMap = new Map();
      dayUpdates.set(dayIndex, itemsMap);
    }
    itemsMap.set(itemIndex, prevDesc);
  }

  const nextDays =
    dayUpdates.size === 0
      ? itinerary.days
      : itinerary.days.map((day, dIdx) => {
          const itemsMap = dayUpdates.get(dIdx);
          if (!itemsMap) return day;
          return {
            ...day,
            items: day.items.map((item, iIdx) =>
              itemsMap.has(iIdx) ? { ...item, description: itemsMap.get(iIdx)! } : item,
            ),
          };
        });

  return {
    ...itinerary,
    title: nextTitle,
    days: nextDays,
  };
}

function mergeConfirmedFields(
  current: Itinerary,
  normalized: Itinerary,
  patch: ItineraryPatchPayload,
  seq: number,
  latestFieldSeq: Map<string, number>,
): Itinerary {
  const nextTitle =
    patch.title !== undefined && latestFieldSeq.get(TITLE_FIELD) === seq
      ? normalized.title
      : current.title;

  const itemPatches = (patch.item_updates ?? []).filter(
    (u) => latestFieldSeq.get(itemFieldKey(u.day_index, u.item_index)) === seq,
  );
  if (itemPatches.length === 0) {
    return nextTitle === current.title ? current : { ...current, title: nextTitle };
  }

  const dayUpdates = new Map<number, Map<number, string>>();
  for (const u of itemPatches) {
    const confirmedDesc = normalized.days[u.day_index]?.items[u.item_index]?.description;
    if (confirmedDesc === undefined) continue;
    let itemsMap = dayUpdates.get(u.day_index);
    if (!itemsMap) {
      itemsMap = new Map();
      dayUpdates.set(u.day_index, itemsMap);
    }
    itemsMap.set(u.item_index, confirmedDesc);
  }

  return {
    ...current,
    title: nextTitle,
    days:
      dayUpdates.size === 0
        ? current.days
        : current.days.map((day, dIdx) => {
            const itemsMap = dayUpdates.get(dIdx);
            if (!itemsMap) return day;
            return {
              ...day,
              items: day.items.map((item, iIdx) =>
                itemsMap.has(iIdx) ? { ...item, description: itemsMap.get(iIdx)! } : item,
              ),
            };
          }),
  };
}

export interface ItineraryPatchCoordinatorOptions {
  patchItinerary: (runId: string, patch: ItineraryPatchPayload) => Promise<unknown>;
  normalizeItinerary: (raw: unknown) => Itinerary | null;
  getItinerary: () => Itinerary | null;
  setItinerary: (updater: (current: Itinerary | null) => Itinerary | null) => void;
  isStaleContext?: (targetRunId: string) => boolean;
  onSuccess?: (title: string) => void;
  onError?: (title: string, description?: string) => void;
}

/**
 * Serialize inline itinerary edits so concurrent edits never clobber newer optimistic state
 * and failures roll back only the affected field rather than an entire stale snapshot.
 */
export function createItineraryPatchCoordinator(options: ItineraryPatchCoordinatorOptions) {
  let queue: Promise<void> = Promise.resolve();
  let latestSeq = 0;
  const latestFieldSeq = new Map<string, number>();
  const fieldBaselines = new Map<string, string>();

  const enqueue = (input: {
    runId: string | null;
    isOffline: boolean;
    updater: (current: Itinerary) => Itinerary;
    patch?: ItineraryPatchPayload;
  }): Promise<void> => {
    const { runId, isOffline, updater, patch } = input;
    const initial = options.getItinerary();
    if (!initial || isOffline) return Promise.resolve();

    const successTitle = patch?.title !== undefined ? "已更新行程标题" : "已更新活动说明";
    const touchedBaselines = patch ? extractPatchFieldBaselines(initial, patch) : new Map<string, string>();

    latestSeq += 1;
    const seq = latestSeq;
    for (const [key, baseline] of touchedBaselines) {
      latestFieldSeq.set(key, seq);
      if (!fieldBaselines.has(key)) {
        fieldBaselines.set(key, baseline);
      }
    }

    options.setItinerary((current) => (current ? updater(current) : current));

    if (!runId || !patch) {
      for (const key of touchedBaselines.keys()) {
        if (latestFieldSeq.get(key) === seq) {
          fieldBaselines.delete(key);
        }
      }
      options.onSuccess?.(successTitle);
      return Promise.resolve();
    }

    const nextTask = queue
      .catch(() => undefined)
      .then(async () => {
        if (options.isStaleContext?.(runId)) return;
        try {
          const updatedRaw = await options.patchItinerary(runId, patch);
          if (options.isStaleContext?.(runId)) return;
          const normalized = options.normalizeItinerary(updatedRaw);
          const confirmed = normalized && extractPatchFieldBaselines(normalized, patch);
          for (const key of touchedBaselines.keys()) {
            if (latestFieldSeq.get(key) === seq) {
              fieldBaselines.delete(key);
            } else if (confirmed?.has(key)) {
              fieldBaselines.set(key, confirmed.get(key)!);
            }
          }
          if (normalized) {
            options.setItinerary((current) => {
              if (seq === latestSeq) return normalized;
              if (!current) return normalized;
              return mergeConfirmedFields(current, normalized, patch, seq, latestFieldSeq);
            });
          }
          options.onSuccess?.(successTitle);
        } catch (err) {
          if (!options.isStaleContext?.(runId)) {
            const rollbackKeys = new Set<string>();
            const rollbackMap = new Map<string, string>();
            for (const key of touchedBaselines.keys()) {
              if (latestFieldSeq.get(key) === seq) {
                rollbackKeys.add(key);
                const baseline = fieldBaselines.get(key);
                if (baseline !== undefined) rollbackMap.set(key, baseline);
                fieldBaselines.delete(key);
              }
            }
            if (rollbackKeys.size > 0) {
              options.setItinerary((current) =>
                current ? rollbackPatchFields(current, rollbackKeys, rollbackMap) : current,
              );
            }
            options.onError?.(
              "保存行程修改失败，已还原",
              err instanceof Error ? err.message : undefined,
            );
          }
        }
      });

    queue = nextTask;
    return nextTask;
  };

  const reset = () => {
    latestSeq += 1;
    latestFieldSeq.clear();
    fieldBaselines.clear();
  };

  return { enqueue, reset };
}
