import { useEffect, useRef, useState } from "react";
import { rememberScenery } from "../../lib/scenery";
import { rememberOrigin } from "../../lib/origin";
import { shouldAutoSaveOfflineTrip } from "../../lib/api";
import { isFailedRunStatus } from "../../lib/failedDraft";
import { clearOfflineTrips, readOfflineTrips, saveOfflineTrip } from "../../lib/offlineCache";
import { isPageReload, readActiveSessionId } from "./sessionState";
import type { BeforeInstallPromptEventLike, WorkbenchState } from "./useWorkbenchState";
import type { WorkbenchActions } from "./contracts";

export function useWorkbenchEffects(
  state: WorkbenchState,
  actions: WorkbenchActions,
) {
  const {
    scenery,
    payload,
    setPayload,
    inspectorOpen,
    setInspectorOpen,
    streamingAnswer,
    origin,
    isLive,
    isSending,
    activeUnsubscribe,
    enrichmentUnsubscribe,
    runGeneration,
    setElapsedMs,
    sidebarOpen,
    setSidebarOpen,
    sidebarRef,
    composerRef,
    messageScrollRef,
    followMessages,
    runStartedAt,
    steerCoordinatorRef,
    isEmpty,
    runStatus,
    isOffline,
    isReplayItinerary,
    itineraryReadOnly,
    setIsOffline,
    publicMode,
    setPublicMode,
    offlineTrips,
    setOfflineTrips,
    portableMode,
    setInstallPromptEvent,
    setCommandOpen,
  } = state;
  const { refreshLiveHistory, refreshModels, newSession, loadLiveSession, loadOfflineTrip } = actions;
  const attemptedSessionRestore = useRef(false);
  const hydratedOfflineRef = useRef(false);
  const healthOfflineLatchedRef = useRef(false);
  const publicModeRef = useRef(publicMode);
  publicModeRef.current = publicMode;
  const [healthProbeTick, setHealthProbeTick] = useState(0);
  useEffect(
    () => () => {
      runGeneration.current += 1;
      activeUnsubscribe.current?.();
      enrichmentUnsubscribe.current?.();
      steerCoordinatorRef.current?.reset();
    },
    [],
  );

  useEffect(() => {
    if (!isLive || isOffline || (publicMode !== null && !healthOfflineLatchedRef.current)) return;
    let active = true;
    void fetch("/api/health")
      .then(async (resp) => {
        if (!active) return;
        if (!resp.ok) {
          healthOfflineLatchedRef.current = true;
          return;
        }
        const data = (await resp.json()) as Record<string, unknown>;
        const nextPublic = !("registry" in data);
        healthOfflineLatchedRef.current = false;
        setPublicMode(nextPublic);
        if (nextPublic) {
          clearOfflineTrips();
          setOfflineTrips([]);
          if (hydratedOfflineRef.current) {
            hydratedOfflineRef.current = false;
            setPayload((current) => current.isCachedItinerary
              ? { ...current, itinerary: null, itineraryRunId: null, isCachedItinerary: false }
              : current);
          }
        } else {
          setOfflineTrips(readOfflineTrips());
        }
      })
      .catch(() => {
        if (!active) return;
        /* Default to non-public when /api/health isn't present (tests/offline). */
        healthOfflineLatchedRef.current = true;
        setPublicMode(false);
        setOfflineTrips(readOfflineTrips());
      });
    return () => {
      active = false;
    };
  }, [isLive, isOffline, publicMode, healthProbeTick]);

  useEffect(() => rememberScenery(scenery), [scenery]);

  useEffect(() => rememberOrigin(origin), [origin]);

  useEffect(() => {
    refreshModels();
  }, []);

  useEffect(() => {
    const onOnline = () => {
      setIsOffline(false);
      if (healthOfflineLatchedRef.current || publicModeRef.current === null) {
        setHealthProbeTick((n) => n + 1);
      }
    };
    const onOffline = () => setIsOffline(true);
    const onFocus = () => {
      if (healthOfflineLatchedRef.current) {
        setHealthProbeTick((n) => n + 1);
      }
    };
    const onBeforeInstall = (event: Event) => {
      event.preventDefault?.();
      setInstallPromptEvent(event as BeforeInstallPromptEventLike);
    };
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    window.addEventListener("focus", onFocus);
    window.addEventListener("beforeinstallprompt", onBeforeInstall);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
      window.removeEventListener("focus", onFocus);
      window.removeEventListener("beforeinstallprompt", onBeforeInstall);
    };
  }, []);

  useEffect(() => {
    const targetRunId = payload.itineraryRunId;
    const effectiveItineraryStatus = payload.itineraryStatus ?? runStatus;
    if (
      !shouldAutoSaveOfflineTrip({
        publicMode,
        itineraryReadOnly,
        isReplayItinerary,
        targetRunId,
        itineraryStatus: effectiveItineraryStatus,
        itinerary: payload.itinerary,
      }) ||
      isFailedRunStatus(effectiveItineraryStatus) ||
      !targetRunId ||
      !payload.itinerary
    ) {
      return;
    }
    const updated = saveOfflineTrip({
      runId: targetRunId,
      itinerary: payload.itinerary,
    });
    setOfflineTrips(updated);
  }, [payload.itinerary, payload.itineraryRunId, payload.itineraryStatus, runStatus, itineraryReadOnly, isReplayItinerary, publicMode]);

  useEffect(() => {
    if (hydratedOfflineRef.current || payload.itinerary) return;
    if ((isOffline || portableMode) && offlineTrips.length > 0) {
      hydratedOfflineRef.current = true;
      loadOfflineTrip(offlineTrips[0].id, { portable: portableMode });
    }
  }, [isOffline, portableMode, payload.itinerary, offlineTrips.length]);

  useEffect(() => {
    const panel = (isEmpty || !inspectorOpen) && sidebarOpen ? sidebarRef.current : null;
    const previousFocus =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    const focusable = () =>
      panel
        ? Array.from(
            panel.querySelectorAll<HTMLElement>(
              'button:not([disabled]), input:not([disabled]), select:not([disabled]), a[href], [tabindex="0"]',
            ),
          ).filter((element) => element.getClientRects().length > 0)
        : [];
    if (panel) focusable()[0]?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.key === "Escape" &&
        !event.defaultPrevented &&
        !event.isComposing &&
        event.keyCode !== 229 &&
        !Array.from(
          document.querySelectorAll('dialog[open], [role="dialog"][aria-modal="true"]'),
        ).some((el) => el !== sidebarRef.current)
      ) {
        setSidebarOpen(false);
        setInspectorOpen(false);
      }
      if (event.key !== "Tab" || !panel) return;
      const elements = focusable();
      const first = elements[0];
      const last = elements[elements.length - 1];
      if (!first || !last) return;
      if (
        event.shiftKey &&
        (document.activeElement === first ||
          !panel.contains(document.activeElement))
      ) {
        event.preventDefault();
        last.focus();
      }
      if (
        !event.shiftKey &&
        (document.activeElement === last ||
          !panel.contains(document.activeElement))
      ) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      if (panel && previousFocus?.isConnected) previousFocus.focus();
    };
  }, [sidebarOpen, inspectorOpen, isEmpty]);

  useEffect(() => {
    if (isEmpty || !followMessages.current) return;
    const frame = window.requestAnimationFrame(() => {
      const scroll = messageScrollRef.current;
      if (scroll) scroll.scrollTop = scroll.scrollHeight;
    });
    return () => window.cancelAnimationFrame(frame);
  }, [payload.messages.length, payload.events.length, isSending, streamingAnswer, isEmpty]);

  useEffect(() => {
    if (!isSending || runStartedAt.current === null) return undefined;
    const tick = () =>
      setElapsedMs(Date.now() - (runStartedAt.current ?? Date.now()));
    tick();
    const timer = window.setInterval(tick, 250);
    return () => window.clearInterval(timer);
  }, [isSending]);

  useEffect(() => {
    if (isLive) void refreshLiveHistory();
  }, [isLive]);

  useEffect(() => {
    if (
      !isLive ||
      isSending ||
      payload.messages.length > 0 ||
      attemptedSessionRestore.current ||
      !state.liveSessions.length
    ) {
      return;
    }
    if (!isPageReload()) {
      attemptedSessionRestore.current = true;
      return;
    }
    const savedId = readActiveSessionId();
    if (!savedId) {
      attemptedSessionRestore.current = true;
      return;
    }
    const matched = state.liveSessions.find(
      (session) => session.session_id === savedId && Boolean(session.latest_run_id),
    );
    if (matched) {
      attemptedSessionRestore.current = true;
      void loadLiveSession(matched);
    }
  }, [isLive, isSending, payload.messages.length, state.liveSessions, loadLiveSession]);

  const shortcutDepsRef = useRef({ newSession, setCommandOpen, composerRef });
  shortcutDepsRef.current = { newSession, setCommandOpen, composerRef };

  useEffect(() => {
    const onShortcut = (event: KeyboardEvent) => {
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      const openModals =
        typeof document !== "undefined"
          ? Array.from(document.querySelectorAll('dialog[open], [role="dialog"][aria-modal="true"]'))
          : [];
      const hasBlockingModal = openModals.some((el) => !el.classList.contains("command-palette-dialog"));
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        if (hasBlockingModal) {
          return;
        }
        event.preventDefault();
        shortcutDepsRef.current.setCommandOpen((open) => !open);
        return;
      }
      if (openModals.length > 0) {
        return;
      }
      if (event.altKey && event.key.toLowerCase() === "n") {
        event.preventDefault();
        shortcutDepsRef.current.newSession();
        window.requestAnimationFrame(() => shortcutDepsRef.current.composerRef.current?.focus());
      }
    };
    document.addEventListener("keydown", onShortcut);
    return () => document.removeEventListener("keydown", onShortcut);
  }, []);
}
