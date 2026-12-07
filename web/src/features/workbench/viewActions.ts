import { api } from "../../lib/api";
import { resolveOrigin } from "../../lib/origin";
import { selectScenery } from "../../lib/scenery";
import { emptyTripPlan } from "../../lib/tripPlan";
import type { InspectorTab } from "../../components/TripDetails";
import type { ReplyReference } from "../../types";
import { createEmptyPayload, rememberActiveSessionId } from "./sessionState";
import type { WorkbenchState } from "./useWorkbenchState";
import type { WorkbenchActions } from "./contracts";
import { runViewTransition } from "../../components/motion";

export function createViewActions(
  state: WorkbenchState,
  getActions: () => WorkbenchActions,
): Pick<
  WorkbenchActions,
  | "rotateScenery"
  | "refreshModels"
  | "invalidatePendingWork"
  | "toggleLiveMode"
  | "newSession"
  | "selectIdea"
  | "openItinerary"
  | "loadOfflineTrip"
  | "replyToToolCard"
  | "locateChatEvidence"
  | "insertMention"
> {
  const {
    setScenery,
    setSceneryChanged,
    setPayload,
    setInspectorTab,
    setInspectorOpen,
    setPortableMode,
    setFocusedMapEntryId,
    offlineTrips,
    setStreamingAnswer,
    setStreamingThinking,
    setReplyTarget,
    setLocateTarget,
    setPendingSections,
    setBackgroundEnrichment,
    setDockOpen,
    setDockTab,
    setDraft,
    setRunStatus,
    setModelLabel,
    modelProfile,
    setModelProfile,
    models,
    setModels,
    setModelsError,
    isLive,
    setIsLive,
    isSending,
    setIsSending,
    activeRunId,
    setActiveRunId,
    setViewedRunId,
    activeUnsubscribe,
    enrichmentUnsubscribe,
    runGeneration,
    displayedRunId,
    historyGeneration,
    replayTimer,
    setHistoryLoading,
    setDestinationImage,
    setDestinationImageLabel,
    setRunProgress,
    setElapsedMs,
    setSendError,
    setSidebarOpen,
    composerRef,
    runStartedAt,
    steerCoordinatorRef,
    setPendingAdoptKeys,
    setQueuedSteerCount,
  } = state;
  const rotateScenery = () => {
    setScenery((current) => selectScenery(current.map((photo) => photo.id)));
    setSceneryChanged(true);
  };

  const refreshModels = () => {
    setModelsError(false);
    void api
      .listModels()
      .then(({ default_profile, models: options }) => {
        const nextProfile =
          models.length > 0 &&
          options.some((option) => option.id === modelProfile)
            ? modelProfile
            : default_profile;
        setModels(options);
        setModelProfile(nextProfile);
        setModelLabel(
          options.find((option) => option.id === nextProfile)?.label ??
            nextProfile,
        );
        setModelsError(false);
      })
      .catch(() => setModelsError(true));
  };

  const invalidatePendingWork = () => {
    setStreamingAnswer("");
    setStreamingThinking("");
    runGeneration.current += 1;
    displayedRunId.current = null;
    historyGeneration.current += 1;
    setHistoryLoading(false);
    steerCoordinatorRef.current?.reset();
    setPendingAdoptKeys([]);
    setQueuedSteerCount(0);
    if (replayTimer.current !== null) {
      window.clearTimeout(replayTimer.current);
      replayTimer.current = null;
    }
    activeUnsubscribe.current?.();
    activeUnsubscribe.current = null;
    enrichmentUnsubscribe.current?.();
    enrichmentUnsubscribe.current = null;
    setBackgroundEnrichment(null);
  };

  const toggleLiveMode = () => {
    const runIdToCancel = isLive ? activeRunId : null;
    const hasPendingWork =
      isSending ||
      activeRunId !== null ||
      activeUnsubscribe.current !== null ||
      replayTimer.current !== null;
    invalidatePendingWork();
    if (hasPendingWork) {
      setIsSending(false);
      setActiveRunId(null);
      setRunProgress(null);
      setElapsedMs(0);
      runStartedAt.current = null;
      if (runIdToCancel) {
        void api.cancelRun(runIdToCancel).catch(() => undefined);
      }
    }
    setIsLive((value) => !value);
  };

  const newSession = () => {
    const runId = activeRunId;
    const shouldCancelRemote = isLive && Boolean(runId);
    invalidatePendingWork();
    if (shouldCancelRemote && runId)
      void api.cancelRun(runId).catch(() => undefined);
    rememberActiveSessionId(null);
    setLocateTarget(null);
    setPayload(createEmptyPayload());
    rotateScenery();
    setDestinationImage(null);
    setDestinationImageLabel("目的地背景");
    setDraft("");
    setReplyTarget(null);
    setStreamingThinking("");
    setPendingSections([]);
    setDockOpen(typeof window === "undefined" || window.innerWidth > 960);
    setDockTab("activity");
    state.setTripPlanDraft(emptyTripPlan(resolveOrigin(state.origin)?.city.name));
    setSendError(null);
    setRunStatus("idle");
    setModelLabel(
      models.find((option) => option.id === modelProfile)?.label ??
        modelProfile,
    );
    setIsSending(false);
    setInspectorTab("overview");
    setInspectorOpen(false);
    setSidebarOpen(false);
    setActiveRunId(null);
    setViewedRunId(null);
    setRunProgress(null);
    setElapsedMs(0);
    runStartedAt.current = null;
  };

  const selectIdea = (prompt: string) => {
    state.setComposerMode("question");
    setDraft(prompt);
    requestAnimationFrame(() => composerRef.current?.focus());
  };

  const openItinerary = (
    tab: InspectorTab = "overview",
    options?: { portable?: boolean; mapEntryId?: string | null },
  ) => {
    if (options?.portable !== undefined) {
      setPortableMode(options.portable);
    }
    if (options?.mapEntryId !== undefined) {
      setFocusedMapEntryId(options.mapEntryId);
    }
    runViewTransition(() => {
      setInspectorTab(tab);
      setInspectorOpen(true);
      setSidebarOpen(false);
    });
  };

  const loadOfflineTrip = (tripId: string, options?: { portable?: boolean }) => {
    const match = offlineTrips.find((entry) => entry.id === tripId) ?? offlineTrips[0];
    if (!match) return;
    invalidatePendingWork();
    setIsSending(false);
    setActiveRunId(null);
    setViewedRunId(match.runId ?? null);
    displayedRunId.current = match.runId ?? null;
    setReplyTarget(null);
    setPendingSections([]);
    setRunProgress(null);
    setElapsedMs(0);
    runStartedAt.current = null;
    setSendError(null);
    setPayload({
      session: {
        id: `offline-${match.id}`,
        title: match.title,
        preview: match.destination || match.title,
        updatedAt: match.savedAt,
        status: "submitted",
      },
      messages: [],
      events: [],
      itinerary: match.itinerary,
      itineraryStatus: "submitted",
      itineraryRunId: match.runId,
      isCachedItinerary: true,
    });
    setRunStatus("submitted");
    if (options?.portable) {
      setPortableMode(true);
      setInspectorTab("days");
      setInspectorOpen(true);
    } else {
      setInspectorTab("overview");
      setInspectorOpen(true);
    }
  };

  const replyToToolCard = (ref: ReplyReference) => {
    state.setComposerMode("question");
    setReplyTarget(ref);
    requestAnimationFrame(() => composerRef.current?.focus());
  };

  const locateChatEvidence = (target: { callId?: string; persona?: string }) => {
    setLocateTarget({ ...target, nonce: Date.now() });
  };

  const insertMention = (mention: string) => {
    state.setComposerMode("question");
    setDraft((current) => {
      const trimmed = current.trimStart();
      if (trimmed.startsWith(mention)) return current;
      return `${mention} ${current}`.replace(/\s{2,}/g, " ");
    });
    requestAnimationFrame(() => composerRef.current?.focus());
  };

  return {
    rotateScenery,
    refreshModels,
    invalidatePendingWork,
    toggleLiveMode,
    newSession,
    selectIdea,
    openItinerary,
    loadOfflineTrip,
    replyToToolCard,
    locateChatEvidence,
    insertMention,
  };
}
