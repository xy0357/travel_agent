import type { Itinerary } from "../types";

export const OFFLINE_CACHE_KEY = "travel_agent_offline_trips_v1";
const MAX_OFFLINE_TRIPS = 3;

export function offlineStorageKey(scope?: string | null): string {
  const clean = typeof scope === "string" ? scope.trim() : "";
  return clean ? `${OFFLINE_CACHE_KEY}:${clean}` : OFFLINE_CACHE_KEY;
}

interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface CachedOfflineTrip {
  id: string;
  runId: string | null;
  title: string;
  destination: string;
  dateRange: string;
  savedAt: string;
  itinerary: Itinerary;
}

function defaultStorage(): StorageLike | null {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      return window.localStorage;
    }
  } catch {
    return null;
  }
  return null;
}

function isValidCachedTrip(value: unknown): value is CachedOfflineTrip {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Record<string, unknown>;
  const itin = candidate.itinerary as Record<string, unknown> | undefined;
  return Boolean(
    typeof candidate.id === "string" &&
      candidate.id.trim() &&
      itin &&
      typeof itin === "object" &&
      Array.isArray(itin.days),
  );
}

export function readOfflineTrips(
  storage: StorageLike | null = defaultStorage(),
  scope?: string | null,
): CachedOfflineTrip[] {
  if (!storage) return [];
  try {
    const raw = storage.getItem(offlineStorageKey(scope));
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isValidCachedTrip).slice(0, MAX_OFFLINE_TRIPS);
  } catch {
    return [];
  }
}

function writeOfflineTrips(
  trips: CachedOfflineTrip[],
  storage: StorageLike | null,
  scope?: string | null,
): CachedOfflineTrip[] {
  const clipped = trips.slice(0, MAX_OFFLINE_TRIPS);
  if (!storage) return clipped;
  try {
    storage.setItem(offlineStorageKey(scope), JSON.stringify(clipped));
    return clipped;
  } catch {
    // Never delete previously saved trips on QuotaExceededError; fail cleanly instead.
    return readOfflineTrips(storage, scope);
  }
}

export function buildOfflineTripId(runId: string | null | undefined, itinerary: Itinerary): string {
  const cleanRun = typeof runId === "string" ? runId.trim() : "";
  if (cleanRun) return cleanRun;
  return `${itinerary.destination || "trip"}-${itinerary.dateRange || itinerary.title || "default"}`;
}

export function saveOfflineTrip(
  input: { runId?: string | null; itinerary: Itinerary; scope?: string | null },
  storage: StorageLike | null = defaultStorage(),
): CachedOfflineTrip[] {
  const scope = input.scope;
  if (!input.itinerary || !Array.isArray(input.itinerary.days) || input.itinerary.days.length === 0) {
    return readOfflineTrips(storage, scope);
  }
  const cleanRun = typeof input.runId === "string" ? input.runId.trim() : "";
  const prev = readOfflineTrips(storage, scope);
  const matchingExisting = !cleanRun
    ? prev.find(
        (entry) =>
          entry.itinerary?.destination === input.itinerary.destination &&
          (entry.itinerary?.dateRange ?? "") === (input.itinerary.dateRange ?? "") &&
          (entry.itinerary?.title ?? "") === (input.itinerary.title ?? ""),
      )
    : undefined;
  const id = matchingExisting?.id ?? buildOfflineTripId(input.runId, input.itinerary);
  const existing = prev.filter((entry) => entry.id !== id);
  const entry: CachedOfflineTrip = {
    id,
    runId: (cleanRun || matchingExisting?.runId) ?? null,
    title: input.itinerary.title || `${input.itinerary.destination}行程`,
    destination: input.itinerary.destination || "未知目的地",
    dateRange: input.itinerary.dateRange || "",
    savedAt: new Date().toISOString(),
    itinerary: input.itinerary,
  };
  return writeOfflineTrips([entry, ...existing].slice(0, MAX_OFFLINE_TRIPS), storage, scope);
}

export function removeOfflineTrip(
  id: string,
  storage: StorageLike | null = defaultStorage(),
  scope?: string | null,
): CachedOfflineTrip[] {
  const remaining = readOfflineTrips(storage, scope).filter((entry) => entry.id !== id);
  if (!storage) return remaining;
  if (remaining.length === 0) {
    clearOfflineTrips(storage, scope);
    return [];
  }
  return writeOfflineTrips(remaining, storage, scope);
}

export function clearOfflineTrips(
  storage: StorageLike | null = defaultStorage(),
  scope?: string | null,
): void {
  if (!storage) return;
  try {
    storage.removeItem(offlineStorageKey(scope));
  } catch {
    // Ignore storage removal failures.
  }
}

export function formatOfflineSizeKb(trips: CachedOfflineTrip[]): number {
  if (!trips.length) return 0;
  try {
    const bytes = new TextEncoder().encode(JSON.stringify(trips)).length;
    return Math.max(1, Math.round(bytes / 1024));
  } catch {
    return Math.max(1, Math.round(JSON.stringify(trips).length / 1024));
  }
}
