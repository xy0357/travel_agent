import { formatSessionTime, rememberActiveSessionId } from "./sessionState";
import { ApiError, api } from "../../lib/api";
import type { RunRecord } from "../../lib/api";
import { isFailedRunStatus } from "../../lib/failedDraft";
import { pushToast } from "../../lib/motionPrimitives";
import { normalizeAgentItinerary } from "../../lib/normalize";
import { watchRunCompletion } from "../../lib/runCompletion";
import { tripPlanIntro } from "../../lib/tripPlan";
import {
  isRetryRequest,
  statusFromApi,
  travelSessionTitle,
} from "../../lib/ui";

import { resolveOrigin, withOrigin } from "../../lib/origin";
import {
  computeItineraryDiffClient,
  inferPendingSectionsClient,
  isDirectToolQuery,
} from "../../lib/groupChat";
import type {
  BackgroundEnrichmentState,
  ChatMessage,
  ReplyReference,
  TraceEvent,
} from "../../types";
import {
  appendFinalAssistantMessage,
  destinationPresentation,
  terminalFallbackAnswer,
} from "./sessionState";
import type { WorkbenchState } from "./useWorkbenchState";
import type { WorkbenchActions } from "./contracts";

export function createRunActions(
  state: WorkbenchState,
  getActions: () => WorkbenchActions,
): Pick<
  WorkbenchActions,
  | "finishLiveRun"
  | "attachLiveRun"
  | "attachBackgroundEnrichment"
  | "retryBackgroundEnrichment"
  | "sendMessage"
  | "adoptToolCard"
  | "quickEditItinerary"
  | "undoRunChange"
  | "replanDayFromNow"
  | "cancelRun"
  | "replayCurrentRun"
> {
  const {
    payload,
    payloadRef,
    setPayload,
    canStartRun,
    skipMemory,
    deepResearch,
    setStreamingAnswer,
    setStreamingThinking,
    replyTarget,
    setReplyTarget,
    setPendingSections,
    setBackgroundEnrichment,
    setDockOpen,
    setDockTab,
    draft,
    setDraft,
    origin,
    runStatus,
    setRunStatus,
    setModelLabel,
    modelProfile,
    models,
    isLive,
    isOffline,
    itineraryReadOnly,
    isSending,
    setIsSending,
    activeRunId,
    setActiveRunId,
    viewedRunId,
    setViewedRunId,
    setReplayRunId,
    activeUnsubscribe,
    enrichmentUnsubscribe,
    runGeneration,
    finishedGeneration,
    displayedRunId,
    historyMutation,
    setDestinationImage,
    setDestinationImageLabel,
    setDestinationImageCredit,
    setRunProgress,
    setElapsedMs,
    setSendError,
    runStartedAt,
    undoInFlight,
    steerCoordinatorRef,
    setPendingAdoptKeys,
    setQueuedSteerCount,
    latestActionsRef,
  } = state;
  const syncCoordinatorUi = () => {
    const coord = steerCoordinatorRef.current;
    if (!coord) return;
    setQueuedSteerCount(coord.queuedCount());
    setPendingAdoptKeys(Array.from(coord.pendingAdoptKeys()));
  };
  const finishLiveRun = async (
    record: RunRecord,
    unsubscribe: () => void,
    generation: number,
  ) => {
    if (generation !== runGeneration.current || finishedGeneration.current === generation) {
      unsubscribe();
      return;
    }
    finishedGeneration.current = generation;
    const runId = record.run_id;
    const directTool = isDirectToolQuery(record.query);
    if (
      !directTool &&
      !record.itinerary &&
      ["submitted", "finished"].includes(record.status)
    ) {
      try {
        record = { ...record, itinerary: await api.getItinerary(runId) };
      } catch {
        /* some completed tasks have no itinerary */
      }
    }
    if (generation !== runGeneration.current) {
      unsubscribe();
      return;
    }
    const itinerary = normalizeAgentItinerary(record.itinerary);
    const nextStatus = statusFromApi(record.status);
    const fallbackText = terminalFallbackAnswer(record);
    const preservePriorOnFailure =
      !itinerary && Boolean(payloadRef.current.itinerary) && isFailedRunStatus(nextStatus);
    const resolvedSessionId = record.session_id ?? payloadRef.current.session.id;
    rememberActiveSessionId(resolvedSessionId);
    if (!record.replay) {
      setReplayRunId(null);
    }
    setPayload((current) => {
      const priorEvents = current.events.filter(
        (event) => event.runId && event.runId !== runId,
      );
      const currentRawEvents =
        (record.events?.length
          ? record.events.filter(
              (event) =>
                event.kind !== "answer_delta" && event.kind !== "thinking_delta",
            )
          : null) ??
        current.events.filter((event) => !event.runId || event.runId === runId);
      const nextEvents = currentRawEvents.map((event) =>
        event.runId ? event : { ...event, runId },
      );
      const hasDiff = nextEvents.some((event) => event.kind === "itinerary_diff");
      const fallbackDiff =
        !hasDiff && current.itinerary && itinerary
          ? computeItineraryDiffClient(current.itinerary, itinerary)
          : null;
      const diffEvent: TraceEvent[] = fallbackDiff
        ? [
            {
              id: `diff-${runId}`,
              kind: "itinerary_diff",
              label: "校验器 · 改动摘要",
              status: "success",
              timestamp: "刚刚",
              runId,
              diff: fallbackDiff,
            },
          ]
        : [];
      const preserveFailedFollowup = !itinerary && Boolean(current.itinerary) && isFailedRunStatus(nextStatus);
      const hasStableTitle =
        Boolean(current.session.title) &&
        current.session.title !== "新的旅行计划" &&
        current.session.title !== "未命名会话";
      const keepExistingTitle =
        hasStableTitle &&
        (directTool ||
          (current.messages.some((message) => message.role === "user") &&
            !itinerary));
      const nextTitle = keepExistingTitle
        ? current.session.title
        : travelSessionTitle(
            record.query,
            record.destination_hint || itinerary?.destination || "",
            itinerary?.days.length,
          );
      return {
        ...current,
        events: [...priorEvents, ...nextEvents, ...diffEvent],
        itinerary: itinerary ?? current.itinerary,
        itineraryStatus: itinerary ? nextStatus : current.itineraryStatus,
        itineraryRunId: itinerary ? runId : current.itineraryRunId,
        isCachedItinerary: !itinerary && current.isCachedItinerary,
        messages: fallbackText
          ? appendFinalAssistantMessage(
              current.messages,
              fallbackText,
              runId,
              "刚刚",
            )
          : current.messages,
        session: {
          ...current.session,
          id: record.session_id ?? current.session.id,
          title: nextTitle,
          status: preserveFailedFollowup ? current.session.status : nextStatus,
          preview: directTool
            ? current.session.preview
            : record.query.slice(0, 30),
        },
      };
    });
    const destination = record.destination_hint || itinerary?.destination || "";
    if (!directTool || destination) {
      const presentation = destinationPresentation(record, destination);
      setDestinationImage(presentation.image);
      setDestinationImageLabel(presentation.label);
      setDestinationImageCredit(presentation.credit);
    }
    if (preservePriorOnFailure) {
      setRunStatus(nextStatus);
      setSendError(fallbackText || "本次追问未能生成新行程，已保留当前可用方案。");
    } else {
      setRunStatus(nextStatus);
      setSendError(null);
    }
    setIsSending(false);
    setStreamingAnswer("");
    setStreamingThinking("");
    setPendingSections([]);
    setDockOpen(typeof window === "undefined" || window.innerWidth > 960);
    setDockTab((currentTab) =>
      itinerary ? "itinerary" : directTool ? currentTab : "activity",
    );
    setActiveRunId(null);
    steerCoordinatorRef.current?.setCurrentRunId(null);
    steerCoordinatorRef.current?.clearInFlightAdoptKeys();
    syncCoordinatorUi();
    setRunProgress(null);
    setElapsedMs(0);
    runStartedAt.current = null;
    if (!preservePriorOnFailure) {
      setViewedRunId(runId);
    }
    if (activeUnsubscribe.current === unsubscribe)
      activeUnsubscribe.current = null;
    unsubscribe();
    if (record.background_enrichment?.status === "running") {
      attachBackgroundEnrichment(runId, record.background_enrichment);
    }
    void getActions().refreshLiveHistory();
  };

  const attachBackgroundEnrichment = (
    runId: string,
    initial: BackgroundEnrichmentState,
  ) => {
    enrichmentUnsubscribe.current?.();
    enrichmentUnsubscribe.current = null;
    setBackgroundEnrichment({ ...initial, run_id: runId });
    const stop = api.subscribeEnrichment(
      runId,
      (event) => {
        const tagged: TraceEvent = event.runId ? event : { ...event, runId };
        if (tagged.kind === "run_progress" && tagged.mode === "background_enrichment") {
          setBackgroundEnrichment((current) =>
            current && current.status === "running"
              ? {
                  ...current,
                  active_persona: tagged.targetPersona ?? current.active_persona,
                  active_tool: tagged.activeTool ?? current.active_tool,
                  label: tagged.label || current.label,
                  elapsed_ms: tagged.latencyMs ?? current.elapsed_ms,
                }
              : current,
          );
          return;
        }
        if (
          tagged.kind === "tool_call" &&
          tagged.mode === "background_enrichment" &&
          tagged.targetPersona
        ) {
          setBackgroundEnrichment((current) =>
            current && current.status === "running"
              ? {
                  ...current,
                  active_persona: tagged.targetPersona ?? current.active_persona,
                  active_tool: tagged.tool ?? current.active_tool,
                  label: tagged.callSummary || current.label,
                }
              : current,
          );
        }
        if (
          tagged.kind === "tool_call" ||
          tagged.kind === "tool_result" ||
          tagged.kind === "agent_progress"
        ) {
          setPayload((current) => {
            const exists = current.events.some(
              (existing) =>
                existing.kind === tagged.kind &&
                (tagged.callId
                  ? existing.callId === tagged.callId
                  : existing.mode === tagged.mode && existing.label === tagged.label) &&
                existing.runId === tagged.runId,
            );
            return exists
              ? current
              : { ...current, events: [...current.events, tagged] };
          });
        }
      },
      () => {
        if (enrichmentUnsubscribe.current !== stop) return;
        enrichmentUnsubscribe.current = null;
        setBackgroundEnrichment(null);
        void getActions().refreshLiveHistory();
      },
      (streamConnected) => {
        if (enrichmentUnsubscribe.current !== stop) return;
        setBackgroundEnrichment((current) => current ? { ...current, streamConnected } : current);
      },
    );
    enrichmentUnsubscribe.current = stop;
  };

  const attachLiveRun = (
    runId: string,
    generation: number,
    initialEvents: TraceEvent[] = [],
  ) => {
    activeUnsubscribe.current?.();
    setActiveRunId(runId);
    steerCoordinatorRef.current?.setCurrentRunId(runId);
    displayedRunId.current = runId;
    const replayed = new Map<string, number>();
    const seenLiveSseIds = new Set<string>();
    const seenLiveKeys = new Set<string>();
    const eventKey = (event: TraceEvent) =>
      JSON.stringify([
        event.kind,
        event.callId ?? "",
        event.step ?? "",
        event.phase ?? "",
        event.timestamp,
        event.label,
        event.tool,
        event.detail,
        event.text ?? "",
      ]);
    for (const event of initialEvents) {
      if (event.sseId) seenLiveSseIds.add(event.sseId);
      const key = eventKey(event);
      replayed.set(key, (replayed.get(key) ?? 0) + 1);
    }
    let stop: () => void = () => {};
    const completion = watchRunCompletion(
      () => api.getRun(runId),
      (record) => finishLiveRun(record, stop, generation),
      () => {
        if (generation === runGeneration.current)
          setSendError("结果同步暂时中断，正在自动重试…");
      },
    );
    const unsubscribe = api.subscribeRun(
      runId,
      (event) => {
        if (generation !== runGeneration.current) return;
        if (event.sseId && seenLiveSseIds.has(event.sseId)) return;
        const key = eventKey(event);
        const remaining = replayed.get(key) ?? 0;
        if (remaining > 0) {
          replayed.set(key, remaining - 1);
          if (event.sseId) seenLiveSseIds.add(event.sseId);
          return;
        }
        const isTransientStream =
          event.kind === "thinking_delta" ||
          event.kind === "answer_delta" ||
          event.kind === "run_progress" ||
          event.kind === "run_heartbeat" ||
          event.kind === "map_preview";
        if (!isTransientStream && seenLiveKeys.has(key)) return;
        if (event.sseId) seenLiveSseIds.add(event.sseId);
        if (!isTransientStream) seenLiveKeys.add(key);
        const tagged: TraceEvent = event.runId ? event : { ...event, runId };
        if (tagged.model) setModelLabel(tagged.model);
        if (tagged.kind === "thinking_delta") {
          setStreamingThinking(tagged.text ?? "");
          if (tagged.text)
            setRunProgress({ ...tagged, phase: "thinking", status: "running" });
        } else if (tagged.kind === "answer_delta") {
          setStreamingAnswer(tagged.text ?? "");
          if (tagged.text) {
            setStreamingThinking("");
            setRunProgress({ ...tagged, phase: "answer", status: "running" });
          }
        } else if (
          tagged.kind === "run_progress" ||
          tagged.kind === "run_heartbeat"
        ) {
          setRunProgress(tagged);
          if (tagged.latencyMs !== undefined) setElapsedMs(tagged.latencyMs);
        } else {
          if (tagged.kind === "llm_reasoning") setStreamingThinking("");
          setPayload((current) => {
            const baseEvents =
              tagged.kind === "agent_progress"
                ? current.events.filter(
                    (existing) =>
                      !(
                        existing.kind === "agent_progress" &&
                        existing.id.startsWith("steer-ack-")
                      ),
                  )
                : current.events;
            return {
              ...current,
              events: [...baseEvents, tagged],
            };
          });
        }
        if (tagged.kind === "run_end" || tagged.phase === "complete") {
          setStreamingThinking("");
          completion.check();
        }
      },
      () => {
        if (generation === runGeneration.current) completion.check();
      },
    );
    let stopped = false;
    stop = () => {
      if (stopped) return;
      stopped = true;
      completion.stop();
      unsubscribe();
    };
    activeUnsubscribe.current = stop;
  };

  const sendMessage = async (
    requestText: string = draft,
    options?: { replyToOverride?: ReplyReference | null; adoptKeys?: string[] },
  ) => {
    const structured = requestText.startsWith(tripPlanIntro + "\n");
    const content = structured ? requestText : withOrigin(requestText, origin);
    if (
      !content ||
      (!structured && origin && !resolveOrigin(origin)) ||
      historyMutation ||
      (isLive &&
        !models.some(
          (option) => option.id === modelProfile && option.configured,
        ))
    )
      return;
    const coord = steerCoordinatorRef.current;
    const activeReply =
      options?.replyToOverride !== undefined
        ? options.replyToOverride
        : replyTarget;
    const directTool = !structured && isDirectToolQuery(content);
    const uidSuffix = Math.random().toString(36).slice(2, 7);
    const userMessageId = `message-${Date.now()}-${uidSuffix}`;
    const ackId = `steer-ack-${Date.now()}-${uidSuffix}`;
    const adoptKeys = options?.adoptKeys ?? [];

    if (isLive && coord && coord.isDispatching()) {
      if (!structured && options?.replyToOverride === undefined) {
        setDraft("");
      }
      if (!structured) {
        setReplyTarget(null);
      }
      const pendingHint = !directTool
        ? inferPendingSectionsClient(content, activeReply)
        : null;
      const queuedMessage: ChatMessage = {
        id: userMessageId,
        role: "user",
        content,
        createdAt: "刚刚",
        ...(activeReply ? { replyTo: activeReply } : {}),
      };
      const queuedAck: TraceEvent | null =
        !directTool && pendingHint
          ? {
              id: ackId,
              kind: "agent_progress",
              label: "Agent · 进度",
              detail: pendingHint.ack,
              pendingSections: pendingHint.sections,
              status: "running",
              timestamp: "刚刚",
            }
          : null;
      const queuedTotal = coord.enqueue({
        query: content,
        rawText: requestText,
        replyTo: activeReply ?? null,
        userMessageId,
        ackId,
        directTool,
        structured,
        adoptKeys,
      });
      syncCoordinatorUi();
      setRunProgress({
        id: `progress-${Date.now()}-${uidSuffix}`,
        kind: "run_progress",
        label: `已加入插话队列（待合并 ${queuedTotal} 条）`,
        status: "running",
        timestamp: "现在",
        phase: "starting",
      });
      setPayload((current) => ({
        ...current,
        messages: [...current.messages, queuedMessage],
        events: [...current.events, ...(queuedAck ? [queuedAck] : [])],
      }));
      return;
    }

    let supersededRunId = coord ? coord.currentRunId : activeRunId;
    let wasSending = isSending && isLive && Boolean(supersededRunId);
    const isFollowUp =
      payloadRef.current.messages.length > 0 && !isRetryRequest(requestText);
    const pendingHint =
      !directTool && (wasSending || (isFollowUp && payloadRef.current.itinerary))
        ? inferPendingSectionsClient(content, activeReply)
        : null;

    setSendError(null);
    setStreamingAnswer("");
    setStreamingThinking("");
    activeUnsubscribe.current?.();
    activeUnsubscribe.current = null;
    if (!directTool || /@(?:点点|小红书)/.test(content)) {
      enrichmentUnsubscribe.current?.();
      enrichmentUnsubscribe.current = null;
      setBackgroundEnrichment(null);
    }
    const prevRunStatus = runStatus;
    const prevDisplayedRunId = displayedRunId.current;
    const preserveExistingItinerary = Boolean(
      (isFollowUp || wasSending || directTool) && payloadRef.current.itinerary,
    );
    displayedRunId.current = null;
    if (!isFollowUp && !wasSending && !directTool) {
      setViewedRunId(null);
    }
    const generation = ++runGeneration.current;
    if (!structured && options?.replyToOverride === undefined) {
      setDraft("");
    }
    if (!structured) {
      setReplyTarget(null);
    }
    setIsSending(true);
    setRunStatus("running");
    runStartedAt.current = Date.now();
    setElapsedMs(0);
    setPendingSections(pendingHint ? pendingHint.sections : []);
    setDockOpen(typeof window === "undefined" || window.innerWidth > 960);
    if (!directTool || !payloadRef.current.itinerary) {
      setDockTab("activity");
    }
    setRunProgress({
      id: `progress-${Date.now()}-${uidSuffix}`,
      kind: "run_progress",
      label: wasSending && !directTool ? "正在接管当前规划" : "正在启动运行",
      status: "running",
      timestamp: "现在",
      phase: "starting",
    });
    const message: ChatMessage = {
      id: userMessageId,
      role: "user",
      content,
      createdAt: "刚刚",
      ...(activeReply ? { replyTo: activeReply } : {}),
    };
    const optimisticAck: TraceEvent | null =
      wasSending && !directTool && pendingHint
        ? {
            id: ackId,
            kind: "agent_progress",
            label: "Agent · 进度",
            detail: pendingHint.ack,
            pendingSections: pendingHint.sections,
            status: "running",
            timestamp: "刚刚",
          }
        : null;
    setPayload((current) => ({
      ...current,
      itinerary: isFollowUp || wasSending || directTool ? current.itinerary : null,
      itineraryStatus: isFollowUp || wasSending || directTool ? current.itineraryStatus : null,
      itineraryRunId: isFollowUp || wasSending || directTool ? current.itineraryRunId : null,
      isCachedItinerary: (isFollowUp || wasSending || directTool) && current.isCachedItinerary,
      messages: [...current.messages, message],
      events:
        isFollowUp || wasSending || directTool
          ? [...current.events, ...(optimisticAck ? [optimisticAck] : [])]
          : isLive
            ? []
            : current.events,
    }));
    if (!isFollowUp && !wasSending && !directTool) {
      setDestinationImage(null);
      setDestinationImageLabel("目的地背景");
    }
    if (isLive) {
      setReplayRunId(null);
      const dispatchToken = coord?.beginDispatch();
      syncCoordinatorUi();
      let currentBatch = {
        query: content,
        rawText: requestText,
        replyTo: activeReply ?? null,
        directTool,
        userMessageIds: [userMessageId],
        ackIds: optimisticAck ? [ackId] : [],
        adoptKeys,
      };
      try {
        while (true) {
          if (generation !== runGeneration.current) {
            break;
          }
          let nextRunId: string;
          if (wasSending && supersededRunId && !currentBatch.directTool) {
            const steered = await api.steerRun(supersededRunId, {
              query: currentBatch.query,
              replyTo: currentBatch.replyTo ?? undefined,
              modelProfile,
            });
            nextRunId = steered.run.run_id;
            if (steered.pendingSections.length) {
              setPendingSections(steered.pendingSections);
            }
          } else {
            if (wasSending && supersededRunId && currentBatch.directTool) {
              setActiveRunId(null);
              coord?.setCurrentRunId(null);
              await api.cancelRun(supersededRunId).catch(() => undefined);
              if (generation !== runGeneration.current) break;
            }
            const created = await api.createRun({
              query: currentBatch.query,
              sessionId: payloadRef.current.session.id,
              modelProfile,
              retryRunId: isRetryRequest(currentBatch.rawText)
                ? (viewedRunId ?? undefined)
                : undefined,
              replyTo: currentBatch.replyTo ?? undefined,
              skipMemory: skipMemory || undefined,
              deepResearch: deepResearch || undefined,
            });
            nextRunId = created.runId;
          }
          const activeSessionId = payloadRef.current.session.id;
          rememberActiveSessionId(activeSessionId);
          if (generation !== runGeneration.current) {
            void api.cancelRun(nextRunId).catch(() => undefined);
            break;
          }
          coord?.setCurrentRunId(nextRunId);
          coord?.clearInFlightAdoptKeys(currentBatch.adoptKeys);
          const msgIdSet = new Set(currentBatch.userMessageIds);
          const ackIdSet = new Set(currentBatch.ackIds);
          setPayload((current) => ({
            ...current,
            messages: current.messages.map((item) =>
              msgIdSet.has(item.id) ? { ...item, runId: nextRunId } : item,
            ),
            events: current.events.map((event) =>
              ackIdSet.has(event.id) ? { ...event, runId: nextRunId } : event,
            ),
          }));

          const queuedNext = coord?.drainNextBatch();
          if (queuedNext) {
            syncCoordinatorUi();
            setRunProgress({
              id: `progress-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              kind: "run_progress",
              label: "正在合并发送排队的新要求…",
              status: "running",
              timestamp: "现在",
              phase: "starting",
            });
            if (!queuedNext.directTool) {
              const queuedHint = inferPendingSectionsClient(
                queuedNext.query,
                queuedNext.replyTo,
              );
              setPendingSections(queuedHint.sections);
            }
            wasSending = true;
            supersededRunId = nextRunId;
            currentBatch = {
              query: queuedNext.query,
              rawText: queuedNext.rawText,
              replyTo: queuedNext.replyTo,
              directTool: queuedNext.directTool,
              userMessageIds: queuedNext.items.map((item) => item.userMessageId),
              ackIds: queuedNext.items.map((item) => item.ackId),
              adoptKeys: queuedNext.adoptKeys,
            };
            continue;
          }
          attachLiveRun(nextRunId, generation);
          break;
        }
      } catch (error) {
        coord?.clearInFlightAdoptKeys(currentBatch.adoptKeys);
        coord?.clearQueueAndTimers();
        if (generation !== runGeneration.current) return;
        const detail =
          error instanceof ApiError && error.message
            ? `无法启动这次规划：${error.message}（HTTP ${error.status}）。你的需求已保留在对话中，可以复制后重试。`
            : "无法启动这次规划，请检查后端服务。你的需求已保留在对话中，可以复制后重试。";
        setSendError(detail);
        if (preserveExistingItinerary) {
          displayedRunId.current = prevDisplayedRunId;
          setRunStatus(prevRunStatus === "running" ? "submitted" : prevRunStatus);
        } else {
          setRunStatus("failed");
        }
        const dropAckSet = new Set(currentBatch.ackIds);
        setPayload((current) => ({
          ...current,
          events: current.events.filter((event) => !dropAckSet.has(event.id)),
        }));
        coord?.setCurrentRunId(null);
        setActiveRunId(null);
        setIsSending(false);
        setPendingSections([]);
        setRunProgress(null);
        setElapsedMs(0);
        runStartedAt.current = null;
      } finally {
        coord?.endDispatch(dispatchToken);
        syncCoordinatorUi();
      }
      return;
    }
    setRunProgress({
      id: `replay-${Date.now()}`,
      kind: "run_progress",
      label: "回放模式不会生成新回答",
      status: "warning",
      timestamp: "现在",
      phase: "complete",
    });
    setRunStatus("cancelled");
    setIsSending(false);
    runStartedAt.current = null;
  };

  const cancelRun = async () => {
    const coord = steerCoordinatorRef.current;
    coord?.clearQueueAndTimers();
    syncCoordinatorUi();
    const runId = coord ? coord.currentRunId : activeRunId;
    if (isLive) {
      if (!runId) {
        setSendError("运行正在启动，请稍后再次点击“停止规划”。");
        return;
      }
      const generation = runGeneration.current;
      try {
        await api.cancelRun(runId);
        if (generation !== runGeneration.current) return;
        const record = await api.getRun(runId);
        if (generation !== runGeneration.current) return;
        if (["queued", "running", "cancelling", "waiting_approval"].includes(record.status)) {
          setRunProgress({
            id: `cancelling-${runId}`,
            kind: "run_progress",
            label: "正在等待服务端确认停止",
            status: "running",
            timestamp: "现在",
            phase: "cancelling",
          });
        } else {
          await finishLiveRun(record, activeUnsubscribe.current ?? (() => {}), generation);
        }
      } catch {
        if (generation === runGeneration.current && displayedRunId.current === runId)
          setSendError("未能确认停止，仍在同步运行状态。请检查后端连接后再次点击“停止规划”。");
      }
      return;
    }
    getActions().invalidatePendingWork();
    setRunStatus("cancelled");
    setIsSending(false);
    setActiveRunId(null);
    runStartedAt.current = null;
    setRunProgress(null);
  };

  const replayCurrentRun = async () => {
    if (isOffline) return;
    if (!isLive || !viewedRunId || isSending) {
      getActions().newSession();
      return;
    }
    getActions().invalidatePendingWork();
    const generation = runGeneration.current;
    setIsSending(true);
    setRunStatus("running");
    runStartedAt.current = Date.now();
    try {
      const created = await api.createRun({
        replay: viewedRunId,
      });
      const record = await api.getRun(created.runId);
      if (generation !== runGeneration.current) return;
      const messages: ChatMessage[] = (record.messages ?? []).map(
        (message, index) => ({
          id: `replay-${record.run_id}-${index}`,
          role: message.role,
          content: message.content,
          createdAt: formatSessionTime(record.ended_at),
          runId: record.run_id,
        }),
      );
      const messagesWithAnswer = appendFinalAssistantMessage(
        messages,
        terminalFallbackAnswer(record),
        record.run_id,
        formatSessionTime(record.ended_at),
      );
      const replayItinerary = normalizeAgentItinerary(record.itinerary);
      const replayStatus = statusFromApi(record.status);
      setPayload((current) => ({
        ...current,
        messages: messagesWithAnswer,
        events: record.events ?? [],
        itinerary: replayItinerary,
        itineraryStatus: replayItinerary ? replayStatus : null,
        itineraryRunId: replayItinerary ? record.run_id : null,
        isCachedItinerary: false,
        session: {
          ...current.session,
          id: record.session_id ?? current.session.id,
          preview: record.query.slice(0, 30),
          status: replayStatus,
        },
      }));
      const destination =
        record.destination_hint || replayItinerary?.destination || "";
      const presentation = destinationPresentation(record, destination);
      setDestinationImage(presentation.image);
      setDestinationImageLabel(presentation.label);
      setDestinationImageCredit(presentation.credit);
      setViewedRunId(record.run_id);
      setReplayRunId(record.run_id);
      setRunStatus(statusFromApi(record.status));
      setRunProgress(null);
      setElapsedMs(0);
      runStartedAt.current = null;
    } catch {
      setReplayRunId(null);
      if (generation === runGeneration.current) setRunStatus("failed");
    } finally {
      if (generation === runGeneration.current) setIsSending(false);
    }
  };
  const adoptToolCard = async (ref: ReplyReference, prompt: string) => {
    const coord = steerCoordinatorRef.current;
    if (!coord) {
      await sendMessage(prompt, { replyToOverride: ref });
      return;
    }
    const isFirstRunRunning = isLive && isSending && !payloadRef.current.itinerary;
    const outcome = coord.scheduleAdopt({
      ref,
      prompt,
      isFirstRunRunning,
      onFlush: ({ ref: mergedRef, prompt: mergedPrompt, keys }) => {
        const latestSend = latestActionsRef.current?.sendMessage ?? sendMessage;
        void latestSend(mergedPrompt, { replyToOverride: mergedRef, adoptKeys: keys });
      },
      onStateChange: syncCoordinatorUi,
    });
    if (outcome === "debounced" && isFirstRunRunning) {
      setRunProgress({
        id: `adopt-debounce-${Date.now()}`,
        kind: "run_progress",
        label: "首次规划生成中，已记下选择，稍后合并接管（已查资料将自动复用）",
        status: "running",
        timestamp: "现在",
        phase: "starting",
      });
    }
  };
  const quickEditItinerary = async (prompt: string) => {
    if (!prompt.trim() || !canStartRun) return;
    await sendMessage(prompt);
  };
  const undoRunChange = async (targetRunId?: string) => {
    const runId = payloadRef.current.itineraryRunId;
    if (
      undoInFlight.current ||
      !runId ||
      (targetRunId && targetRunId !== runId) ||
      !isLive ||
      isOffline ||
      isSending ||
      itineraryReadOnly
    ) return;
    undoInFlight.current = true;
    const generation = runGeneration.current;
    try {
      setSendError(null);
      const result = await api.undoRun(runId);
      if (generation !== runGeneration.current) return;
      setPayload((current) => current.itineraryRunId !== runId ? current : ({
        ...current,
        itinerary: result.itinerary ?? current.itinerary,
        itineraryStatus: result.itinerary ? "submitted" : current.itineraryStatus,
        events: result.diff
          ? [
              ...current.events,
              {
                id: `undo-diff-${runId}-${Date.now()}`,
                kind: "itinerary_diff",
                label: "校验器 · 改动摘要",
                status: "success",
                timestamp: "刚刚",
                runId,
                diff: result.diff,
              },
            ]
          : current.events,
      }));
      if (result.session_id) {
        try {
          const timeline = await api.getSessionTimeline(result.session_id);
          if (generation !== runGeneration.current) return;
          setPayload((current) => ({
            ...current,
            events: timeline.events.length ? timeline.events : current.events,
          }));
        } catch {
          // Keep optimistic undo state if timeline refresh fails.
        }
      }
      void getActions().refreshLiveHistory();
      pushToast({ title: "已撤销最近一次修改", tone: "success" });
    } catch (error) {
      if (generation !== runGeneration.current) return;
      const code =
        error instanceof ApiError
          ? error.code
          : error instanceof Error
            ? error.message
            : "";
      setSendError(
        code === "UNDO_UNAVAILABLE"
          ? "该次修改不可撤销或已被撤销。"
          : "撤销失败，请检查后端服务。",
      );
    } finally {
      undoInFlight.current = false;
    }
  };
  const replanDayFromNow = async (
    input: { dayIndex: number; currentTime?: string; skipTitles?: string[]; reason?: string },
    targetRunId?: string,
  ) => {
    const runId = payloadRef.current.itineraryRunId;
    if (itineraryReadOnly || (targetRunId && targetRunId !== runId)) return;
    if (!runId || !isLive || isSending) {
      const skipPart = input.skipTitles?.length ? `，跳过${input.skipTitles.join("、")}` : "";
      const clock = input.currentTime ? `现在${input.currentTime}，` : "";
      await quickEditItinerary(
        `@本地模型 ${clock}第${input.dayIndex + 1}天从现在开始重排${skipPart}`,
      );
      return;
    }
    const generation = runGeneration.current;
    try {
      setSendError(null);
      const result = await api.replanFromNow(runId, {
        day_index: input.dayIndex,
        current_time: input.currentTime,
        skip_titles: input.skipTitles,
        reason: input.reason,
      });
      if (generation !== runGeneration.current) return;
      setPayload((current) => current.itineraryRunId !== runId ? current : ({
        ...current,
        itinerary: result.itinerary ?? current.itinerary,
        events: result.diff
          ? [
              ...current.events,
              {
                id: `replan-diff-${runId}-${Date.now()}`,
                kind: "itinerary_diff",
                label: "应急重排 · 改动摘要",
                status: "success",
                timestamp: "刚刚",
                runId,
                diff: result.diff,
              },
            ]
          : current.events,
      }));
      if (result.session_id) {
        try {
          const timeline = await api.getSessionTimeline(result.session_id);
          if (generation !== runGeneration.current) return;
          setPayload((current) => ({
            ...current,
            events: timeline.events.length ? timeline.events : current.events,
          }));
        } catch {
          // Keep optimistic emergency-replan state if timeline refresh fails.
        }
      }
      void getActions().refreshLiveHistory();
      pushToast({ title: `已完成第 ${input.dayIndex + 1} 天应急重排`, tone: "success" });
    } catch (error) {
      if (generation !== runGeneration.current) return;
      setSendError(error instanceof Error ? error.message : "行中应急重排失败，请稍后重试。");
    }
  };
  const retryBackgroundEnrichment = async (
    persona: "点点" | "小红书",
    runId?: string,
  ) => {
    if (!isLive || isOffline || itineraryReadOnly) return;
    const targetRunId =
      runId ||
      payloadRef.current.itineraryRunId ||
      viewedRunId ||
      activeRunId ||
      displayedRunId.current;
    if (!targetRunId) return;
    const generation = runGeneration.current;
    try {
      setSendError(null);
      const result = await api.retryEnrichment(targetRunId, persona);
      if (generation !== runGeneration.current) return;
      if (
        displayedRunId.current &&
        displayedRunId.current !== targetRunId &&
        payloadRef.current.itineraryRunId !== targetRunId
      ) return;
      if (result.background_enrichment) {
        attachBackgroundEnrichment(targetRunId, result.background_enrichment);
      }
    } catch (error) {
      if (generation !== runGeneration.current) return;
      setSendError(error instanceof Error ? error.message : `${persona}后台攻略重试失败`);
    }
  };

  return {
    finishLiveRun,
    attachLiveRun,
    attachBackgroundEnrichment,
    retryBackgroundEnrichment,
    sendMessage,
    adoptToolCard,
    quickEditItinerary,
    undoRunChange,
    replanDayFromNow,
    cancelRun,
    replayCurrentRun,
  };
}
