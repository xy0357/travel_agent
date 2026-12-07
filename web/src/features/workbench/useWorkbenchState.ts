import { useMemo, useRef, useState } from "react";
import { computeItineraryReadOnly, type ModelOption, type SessionRecord } from "../../lib/api";
import { filterSessions } from "../../lib/ui";
import { emptyTripPlan, runModelUsage } from "../../lib/tripPlan";
import { getInitialScenery } from "../../lib/scenery";
import { readOfflineTrips, type CachedOfflineTrip } from "../../lib/offlineCache";
import type { InspectorTab } from "../../components/TripDetails";
import { readOrigin, resolveOrigin } from "../../lib/origin";
import { SteerDispatchCoordinator } from "../../lib/steerQueue";
import type { WorkbenchActions } from "./contracts";
import type {
  BackgroundEnrichmentState,
  ChatLocateTarget,
  ReplayPayload,
  ReplyReference,
  RunStatus,
  TraceEvent,
} from "../../types";
import { createEmptyPayload } from "./sessionState";

export interface BeforeInstallPromptEventLike extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

export function useWorkbenchState() {
  const [scenery, setScenery] = useState(getInitialScenery);

  const [sceneryChanged, setSceneryChanged] = useState(false);

  const [payload, setPayload] = useState<ReplayPayload>(() =>
    createEmptyPayload(),
  );
  const payloadRef = useRef(payload);
  payloadRef.current = payload;

  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("overview");

  const [inspectorOpen, setInspectorOpen] = useState(false);

  const [portableMode, setPortableMode] = useState(
    () =>
      typeof window !== "undefined" &&
      new URLSearchParams(window.location.search).get("portable") === "1",
  );
  const [focusedMapEntryId, setFocusedMapEntryId] = useState<string | null>(null);
  const [isOffline, setIsOffline] = useState(
    () => typeof navigator !== "undefined" && !navigator.onLine,
  );
  const [replayRunId, setReplayRunId] = useState<string | null>(null);
  const [publicMode, setPublicMode] = useState<boolean | null>(null);
  const [offlineTrips, setOfflineTrips] = useState<CachedOfflineTrip[]>(() =>
    (typeof navigator !== "undefined" && !navigator.onLine) ||
    (typeof window !== "undefined" && new URLSearchParams(window.location.search).get("portable") === "1")
      ? readOfflineTrips()
      : [],
  );
  const [installPromptEvent, setInstallPromptEvent] =
    useState<BeforeInstallPromptEventLike | null>(null);

  const [activeDialog, setActiveDialog] = useState<
    "settings" | "destinations" | "compare" | "wishlist" | null
  >(null);
  const [commandOpen, setCommandOpen] = useState(false);

  const [streamingAnswer, setStreamingAnswer] = useState("");
  const [streamingThinking, setStreamingThinking] = useState("");
  const [replyTarget, setReplyTarget] = useState<ReplyReference | null>(null);
  const [locateTarget, setLocateTarget] = useState<ChatLocateTarget | null>(null);
  const [pendingSections, setPendingSections] = useState<string[]>([]);
  const [backgroundEnrichment, setBackgroundEnrichment] = useState<(BackgroundEnrichmentState & {
    streamConnected?: boolean;
  }) | null>(null);
  const [dockOpen, setDockOpen] = useState(() =>
    typeof window === "undefined" ? true : window.innerWidth > 960,
  );
  const [dockTab, setDockTab] = useState<"activity" | "itinerary" | "wishlist">("activity");



  const [draft, setDraft] = useState("");
  const [composerMode, setComposerMode] = useState<"question" | "plan">("question");

  const [origin, setOrigin] = useState(readOrigin);
  const [tripPlanDraft, setTripPlanDraft] = useState(() => emptyTripPlan(resolveOrigin(origin)?.city.name));

  const [runStatus, setRunStatus] = useState<RunStatus>(payload.session.status);

  const [modelLabel, setModelLabel] = useState("后端默认模型");

  const [modelProfile, setModelProfile] = useState("ollama-qwen3.5-4b");

  const [models, setModels] = useState<ModelOption[]>([]);

  const [modelsError, setModelsError] = useState(false);

  const [isLive, setIsLive] = useState(true);

  const [isSending, setIsSending] = useState(false);

  const [activeRunId, setActiveRunId] = useState<string | null>(null);

  const [viewedRunId, setViewedRunId] = useState<string | null>(null);
  const isReplayItinerary = Boolean(
    replayRunId &&
    !payload.isCachedItinerary &&
    (payload.itineraryRunId === replayRunId || viewedRunId === replayRunId),
  );
  const itineraryReadOnly = computeItineraryReadOnly({
    isOffline,
    isCachedItinerary: Boolean(payload.isCachedItinerary),
    isReplayItinerary,
  });

  const activeUnsubscribe = useRef<(() => void) | null>(null);
  const enrichmentUnsubscribe = useRef<(() => void) | null>(null);

  const runGeneration = useRef(0);
  const finishedGeneration = useRef(-1);

  const displayedRunId = useRef<string | null>(null);

  const historyGeneration = useRef(0);

  const replayTimer = useRef<number | null>(null);

  const [liveSessions, setLiveSessions] = useState<SessionRecord[]>([]);

  const [historyLoading, setHistoryLoading] = useState(false);

  const [historyError, setHistoryError] = useState(false);

  const [historyCollapsed, setHistoryCollapsed] = useState(false);

  const [historyClearConfirm, setHistoryClearConfirm] = useState(false);

  const [historyMutation, setHistoryMutation] = useState<
    "clear" | "restore" | null
  >(null);

  const [historyMutationError, setHistoryMutationError] = useState<
    string | null
  >(null);

  const [historyNotice, setHistoryNotice] = useState<string | null>(null);

  const [historyUndoToken, setHistoryUndoToken] = useState<string | null>(null);

  const historyClearButtonRef = useRef<HTMLButtonElement | null>(null);

  const historyUndoButtonRef = useRef<HTMLButtonElement | null>(null);

  const [destinationImage, setDestinationImage] = useState<string | null>(null);

  const [destinationImageLabel, setDestinationImageLabel] =
    useState("目的地背景");

  const [destinationImageCredit, setDestinationImageCredit] = useState<
    string | null
  >(null);

  const [runProgress, setRunProgress] = useState<TraceEvent | null>(null);

  const [elapsedMs, setElapsedMs] = useState(0);

  const [sendError, setSendError] = useState<string | null>(null);
  const [skipMemory, setSkipMemory] = useState(false);
  const [deepResearch, setDeepResearch] = useState(false);

  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [historySearch, setHistorySearch] = useState("");

  const sidebarRef = useRef<HTMLElement | null>(null);

  const composerRef = useRef<HTMLTextAreaElement | null>(null);

  const messageScrollRef = useRef<HTMLDivElement | null>(null);

  const followMessages = useRef(true);

  const runStartedAt = useRef<number | null>(null);
  const undoInFlight = useRef(false);
  const steerCoordinatorRef = useRef<SteerDispatchCoordinator | null>(null);
  if (steerCoordinatorRef.current === null) {
    steerCoordinatorRef.current = new SteerDispatchCoordinator();
  }
  const [pendingAdoptKeys, setPendingAdoptKeys] = useState<string[]>([]);
  const [queuedSteerCount, setQueuedSteerCount] = useState(0);
  const latestActionsRef = useRef<WorkbenchActions | null>(null);

  const isEmpty = payload.messages.length === 0 && !isSending;

  const visibleSessions = useMemo(
    () => filterSessions(liveSessions, historySearch),
    [liveSessions, historySearch],
  );

  const tokenUsage = useMemo(() => runModelUsage(payload.events), [payload.events]);

  const canStartRun =
    !isOffline &&
    !historyMutation &&
    (!isLive ||
      Boolean(models.find((option) => option.id === modelProfile)?.configured));
  const canSend = Boolean(draft.trim()) && (!origin || Boolean(resolveOrigin(origin))) && canStartRun;
  return {
    composerMode,
    setComposerMode,
    tripPlanDraft,
    setTripPlanDraft,
    canStartRun,
    scenery,
    setScenery,
    sceneryChanged,
    setSceneryChanged,
    payload,
    payloadRef,
    setPayload,
    inspectorTab,
    setInspectorTab,
    inspectorOpen,
    setInspectorOpen,
    portableMode,
    setPortableMode,
    focusedMapEntryId,
    setFocusedMapEntryId,
    isOffline,
    setIsOffline,
    replayRunId,
    setReplayRunId,
    isReplayItinerary,
    itineraryReadOnly,
    publicMode,
    setPublicMode,
    offlineTrips,
    setOfflineTrips,
    installPromptEvent,
    setInstallPromptEvent,
    activeDialog,
    setActiveDialog,
    commandOpen,
    setCommandOpen,
    streamingAnswer,
    setStreamingAnswer,
    streamingThinking,
    setStreamingThinking,
    replyTarget,
    setReplyTarget,
    locateTarget,
    setLocateTarget,
    pendingSections,
    setPendingSections,
    backgroundEnrichment,
    setBackgroundEnrichment,
    dockOpen,
    setDockOpen,
    dockTab,
    setDockTab,
    draft,
    setDraft,
    origin,
    setOrigin,
    runStatus,
    setRunStatus,
    modelLabel,
    setModelLabel,
    modelProfile,
    setModelProfile,
    models,
    setModels,
    modelsError,
    setModelsError,
    skipMemory,
    setSkipMemory,
    deepResearch,
    setDeepResearch,
    isLive,
    setIsLive,
    isSending,
    setIsSending,
    activeRunId,
    setActiveRunId,
    viewedRunId,
    setViewedRunId,
    activeUnsubscribe,
    enrichmentUnsubscribe,
    runGeneration,
    finishedGeneration,
    displayedRunId,
    historyGeneration,
    replayTimer,
    liveSessions,
    setLiveSessions,
    historyLoading,
    setHistoryLoading,
    historyError,
    setHistoryError,
    historyCollapsed,
    setHistoryCollapsed,
    historyClearConfirm,
    setHistoryClearConfirm,
    historyMutation,
    setHistoryMutation,
    historyMutationError,
    setHistoryMutationError,
    historyNotice,
    setHistoryNotice,
    historyUndoToken,
    setHistoryUndoToken,
    historyClearButtonRef,
    historyUndoButtonRef,
    destinationImage,
    setDestinationImage,
    destinationImageLabel,
    setDestinationImageLabel,
    destinationImageCredit,
    setDestinationImageCredit,
    runProgress,
    setRunProgress,
    elapsedMs,
    setElapsedMs,
    sendError,
    setSendError,
    sidebarOpen,
    setSidebarOpen,
    historySearch,
    setHistorySearch,
    sidebarRef,
    composerRef,
    messageScrollRef,
    followMessages,
    runStartedAt,
    undoInFlight,
    steerCoordinatorRef,
    pendingAdoptKeys,
    setPendingAdoptKeys,
    queuedSteerCount,
    setQueuedSteerCount,
    latestActionsRef,
    isEmpty,
    visibleSessions,
    tokenUsage,
    canSend,
  };
}
export type WorkbenchState = ReturnType<typeof useWorkbenchState>;
