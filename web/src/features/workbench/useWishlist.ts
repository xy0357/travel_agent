import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, canonicalWorkspaceKey } from "../../lib/api";
import { pushToast } from "../../lib/motionPrimitives";
import { inferWishlistCategory } from "../../lib/workspace";
import type { WishlistCategory, WishlistItem, WorkspaceDocument, WorkspaceState } from "../../lib/workspace";

const emptyDoc = (): WorkspaceDocument => ({
  tasks: [],
  notes: "",
  expenses: [],
  companions: [],
  wishlist: [],
});

const normalizeWorkspaceState = (raw: Partial<WorkspaceState>): WorkspaceState => {
  const rawDoc = raw.document && typeof raw.document === "object" ? raw.document : emptyDoc();
  return {
    revision: typeof raw.revision === "number" ? raw.revision : 0,
    updated_at: raw.updated_at ?? null,
    document: {
      tasks: Array.isArray(rawDoc.tasks) ? rawDoc.tasks : [],
      notes: typeof rawDoc.notes === "string" ? rawDoc.notes : "",
      expenses: Array.isArray(rawDoc.expenses) ? rawDoc.expenses : [],
      companions: Array.isArray(rawDoc.companions) ? rawDoc.companions : [],
      wishlist: Array.isArray(rawDoc.wishlist) ? rawDoc.wishlist : [],
    },
  };
};

const newWishlistId = () =>
  `wl_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;

export interface AddWishlistInput {
  name: string;
  category?: WishlistCategory;
  source_persona?: string;
  note?: string;
}

export function useWishlist({
  runId,
  sessionId,
  isLive,
}: {
  runId: string | null;
  sessionId: string;
  isLive: boolean;
}) {
  const [wishlist, setWishlist] = useState<WishlistItem[]>([]);
  const workspaceKey = canonicalWorkspaceKey(sessionId, runId);
  const serverStateRef = useRef<Record<string, WorkspaceState>>({});
  const putQueueRef = useRef<Promise<void>>(Promise.resolve());
  const pendingMutationsRef = useRef(0);
  const pendingMutationsByKeyRef = useRef<Record<string, number>>({});
  const prevSessionRef = useRef<string>(sessionId);
  const prevRunIdRef = useRef<string | null>(runId);
  const activeRunIdRef = useRef<string | null>(runId);
  activeRunIdRef.current = runId;
  const activeWorkspaceKeyRef = useRef<string | null>(workspaceKey);
  activeWorkspaceKeyRef.current = workspaceKey;
  const lastValidRunIdRef = useRef<string | null>(runId);
  if (runId) {
    lastValidRunIdRef.current = runId;
  }
  const mutatedKeyRef = useRef<string | null>(null);
  const wishlistRef = useRef<WishlistItem[]>(wishlist);
  wishlistRef.current = wishlist;

  useEffect(() => {
    const sessionChanged = prevSessionRef.current !== sessionId;
    const prevRunId = prevRunIdRef.current;
    const runChanged = prevRunId !== runId;
    prevSessionRef.current = sessionId;
    prevRunIdRef.current = runId;
    const pendingPreRunItems =
      !sessionChanged && runChanged && !prevRunId && runId
        ? wishlistRef.current
        : [];
    if (sessionChanged) {
      mutatedKeyRef.current = null;
      lastValidRunIdRef.current = runId;
      wishlistRef.current = [];
      setWishlist([]);
    }
    if (!isLive || !runId) {
      return undefined;
    }
    const controller = new AbortController();
    const syncWorkspace = async () => {
      if (workspaceKey && (pendingMutationsByKeyRef.current[workspaceKey] ?? 0) > 0) {
        await putQueueRef.current.catch(() => undefined);
      }
      if (controller.signal.aborted) return;
      const data = await api.getWorkspace(runId, controller.signal);
      if (controller.signal.aborted || !data || typeof data !== "object") return;
      if (workspaceKey && (pendingMutationsByKeyRef.current[workspaceKey] ?? 0) > 0) {
        return;
      }
      const normalized = normalizeWorkspaceState(data);
      const remoteWishlist = normalized.document.wishlist ?? [];
      const stateKey = workspaceKey ?? runId;
      serverStateRef.current[stateKey] = normalized;
      if (pendingPreRunItems.length > 0) {
        const seen = new Set(remoteWishlist.map((item) => item.name.trim().toLowerCase()));
        const merged = [
          ...pendingPreRunItems.filter((item) => !seen.has(item.name.trim().toLowerCase())),
          ...remoteWishlist,
        ].slice(0, 100);
        wishlistRef.current = merged;
        setWishlist(merged);
        const toFlush = pendingPreRunItems.filter((item) => !seen.has(item.name.trim().toLowerCase()));
        if (toFlush.length > 0) {
          mutatedKeyRef.current = stateKey;
          enqueueWishlistDelta((base) => {
            const baseSeen = new Set(base.map((item) => item.name.trim().toLowerCase()));
            return [
              ...toFlush.filter((item) => !baseSeen.has(item.name.trim().toLowerCase())),
              ...base,
            ].slice(0, 100);
          }, remoteWishlist);
        }
        return;
      }
      if (mutatedKeyRef.current !== stateKey) {
        wishlistRef.current = remoteWishlist;
        setWishlist(remoteWishlist);
      }
    };
    void syncWorkspace().catch(() => {
      /* Keep local wishlist resilient when offline or mock lacks /workspace. */
    });
    return () => controller.abort();
  }, [runId, sessionId, workspaceKey, isLive]);

  useEffect(() => {
    if (typeof window === "undefined") return undefined;
    const onSynced = (event: Event) => {
      const detail = (
        event as CustomEvent<{ runId?: string; workspaceKey?: string | null; state?: WorkspaceState }>
      ).detail;
      if (!detail?.state) return;
      const eventKey = detail.workspaceKey ?? canonicalWorkspaceKey(undefined, detail.runId);
      if (!eventKey) return;
      const normalized = normalizeWorkspaceState(detail.state);
      serverStateRef.current[eventKey] = normalized;
      const matchesActive =
        detail.workspaceKey && workspaceKey
          ? detail.workspaceKey === workspaceKey
          : detail.runId === runId;
      if (matchesActive && (pendingMutationsByKeyRef.current[eventKey] ?? pendingMutationsRef.current) === 0) {
        const syncedWishlist = normalized.document.wishlist ?? [];
        wishlistRef.current = syncedWishlist;
        setWishlist(syncedWishlist);
      }
    };
    window.addEventListener("journey:workspace-synced", onSynced);
    return () => window.removeEventListener("journey:workspace-synced", onSynced);
  }, [runId, workspaceKey]);

  const enqueueWishlistDelta = useCallback(
    (
      applyDelta: (baseWishlist: WishlistItem[]) => WishlistItem[],
      rollbackWishlist: WishlistItem[],
    ) => {
      const targetRunId = runId ?? lastValidRunIdRef.current;
      if (!isLive || !targetRunId) return;
      const targetWorkspaceKey = canonicalWorkspaceKey(sessionId, targetRunId) ?? targetRunId;
      mutatedKeyRef.current = targetWorkspaceKey;
      pendingMutationsRef.current += 1;
      pendingMutationsByKeyRef.current[targetWorkspaceKey] =
        (pendingMutationsByKeyRef.current[targetWorkspaceKey] ?? 0) + 1;
      putQueueRef.current = putQueueRef.current
        .catch(() => undefined)
        .then(async () => {
          const attemptSave = async (forceRefetch: boolean, allowRetry: boolean): Promise<void> => {
            let current = forceRefetch ? undefined : serverStateRef.current[targetWorkspaceKey];
            if (!current) {
              try {
                const fetched = await api.getWorkspace(targetRunId);
                if (fetched && typeof fetched === "object" && fetched.document) {
                  current = normalizeWorkspaceState(fetched);
                  serverStateRef.current[targetWorkspaceKey] = current;
                }
              } catch {
                /* Fall back to revision 0 */
              }
            }
            const base = current ?? { revision: 0, updated_at: null, document: emptyDoc() };
            const nextWishlist = applyDelta(base.document.wishlist ?? []);
            const nextDoc: WorkspaceDocument = {
              tasks: Array.isArray(base.document.tasks) ? base.document.tasks : [],
              notes: typeof base.document.notes === "string" ? base.document.notes : "",
              expenses: Array.isArray(base.document.expenses) ? base.document.expenses : [],
              companions: Array.isArray(base.document.companions) ? base.document.companions : [],
              wishlist: nextWishlist,
            };
            try {
              const updatedRaw = await api.putWorkspace(targetRunId, {
                revision: base.revision,
                document: nextDoc,
              });
              const updated = normalizeWorkspaceState(updatedRaw);
              serverStateRef.current[targetWorkspaceKey] = updated;
              const syncedWishlist = updated.document.wishlist ?? nextWishlist;
              const remainingForKey = pendingMutationsByKeyRef.current[targetWorkspaceKey] ?? 0;
              if (remainingForKey <= 1 && targetWorkspaceKey === activeWorkspaceKeyRef.current) {
                wishlistRef.current = syncedWishlist;
                setWishlist(syncedWishlist);
              }
              if (typeof window !== "undefined") {
                window.dispatchEvent(
                  new CustomEvent("journey:workspace-synced", {
                    detail: {
                      runId: targetRunId,
                      workspaceKey: targetWorkspaceKey,
                      state: updated,
                    },
                  }),
                );
              }
            } catch (err) {
              if (
                allowRetry &&
                err instanceof ApiError &&
                err.status === 409 &&
                (!err.code || err.code === "WORKSPACE_CONFLICT")
              ) {
                const prevServerState = serverStateRef.current[targetWorkspaceKey];
                delete serverStateRef.current[targetWorkspaceKey];
                try {
                  await attemptSave(true, false);
                } catch (retryErr) {
                  if (!serverStateRef.current[targetWorkspaceKey] && prevServerState) {
                    serverStateRef.current[targetWorkspaceKey] = prevServerState;
                  }
                  const fallbackList =
                    serverStateRef.current[targetWorkspaceKey]?.document.wishlist ?? rollbackWishlist;
                  const remainingForKey = pendingMutationsByKeyRef.current[targetWorkspaceKey] ?? 0;
                  if (remainingForKey <= 1 && targetWorkspaceKey === activeWorkspaceKeyRef.current) {
                    wishlistRef.current = fallbackList;
                    setWishlist(fallbackList);
                  }
                  pushToast({
                    title: "候选池同步冲突，已还原更改",
                    description: retryErr instanceof Error ? retryErr.message : undefined,
                    tone: "error",
                  });
                }
                return;
              }
              throw err;
            }
          };
          try {
            await attemptSave(false, true);
          } catch (saveErr) {
            const fallbackList =
              serverStateRef.current[targetWorkspaceKey]?.document.wishlist ?? rollbackWishlist;
            const remainingForKey = pendingMutationsByKeyRef.current[targetWorkspaceKey] ?? 0;
            if (remainingForKey <= 1 && targetWorkspaceKey === activeWorkspaceKeyRef.current) {
              wishlistRef.current = fallbackList;
              setWishlist(fallbackList);
            }
            pushToast({
              title: "候选池保存失败，已还原更改",
              description: saveErr instanceof Error ? saveErr.message : "请检查网络连接后重试",
              tone: "error",
            });
          } finally {
            pendingMutationsRef.current = Math.max(0, pendingMutationsRef.current - 1);
            pendingMutationsByKeyRef.current[targetWorkspaceKey] = Math.max(
              0,
              (pendingMutationsByKeyRef.current[targetWorkspaceKey] ?? 1) - 1,
            );
          }
        });
    },
    [runId, sessionId, isLive],
  );

  const addWishlistItem = useCallback(
    (input: AddWishlistInput) => {
      const cleanName = input.name.trim().slice(0, 120);
      if (!cleanName) return false;
      const existing = wishlistRef.current;
      if (existing.some((item) => item.name.trim().toLowerCase() === cleanName.toLowerCase())) {
        return false;
      }
      if (existing.length >= 100) return false;
      const nextItem: WishlistItem = {
        id: newWishlistId(),
        name: cleanName,
        category: input.category ?? inferWishlistCategory(cleanName, input.note),
        source_persona: (input.source_persona ?? "").trim().slice(0, 40),
        note: (input.note ?? "").trim().slice(0, 200),
      };
      const nextList = [nextItem, ...existing];
      wishlistRef.current = nextList;
      setWishlist(nextList);
      enqueueWishlistDelta(
        (base) => {
          if (base.some((item) => item.name.trim().toLowerCase() === cleanName.toLowerCase())) {
            return base;
          }
          return [nextItem, ...base].slice(0, 100);
        },
        existing,
      );
      return true;
    },
    [enqueueWishlistDelta],
  );

  const removeWishlistItems = useCallback(
    (ids: string[]) => {
      const idSet = new Set(ids);
      if (idSet.size === 0) return;
      const existing = wishlistRef.current;
      const nextList = existing.filter((item) => !idSet.has(item.id));
      wishlistRef.current = nextList;
      setWishlist(nextList);
      enqueueWishlistDelta(
        (base) => base.filter((item) => !idSet.has(item.id)),
        existing,
      );
    },
    [enqueueWishlistDelta],
  );

  const removeWishlistItem = useCallback(
    (id: string) => removeWishlistItems([id]),
    [removeWishlistItems],
  );

  const wishlistNames = useMemo(
    () => new Set(wishlist.map((item) => item.name.trim().toLowerCase())),
    [wishlist],
  );

  return {
    wishlist,
    wishlistNames,
    addWishlistItem,
    removeWishlistItem,
    removeWishlistItems,
  };
}
