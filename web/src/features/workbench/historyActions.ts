import { formatSessionTime, rememberActiveSessionId } from "./sessionState";
import { api, normalizeReplyTo } from "../../lib/api";
import type { RunRecord, SessionRecord, SessionTimelineResponse } from "../../lib/api";
import { normalizeAgentItinerary } from "../../lib/normalize";
import { isFailedRunStatus } from "../../lib/failedDraft";
import { statusFromApi, travelSessionTitle } from "../../lib/ui";

import type { ChatMessage, TraceEvent } from "../../types";
import {
  appendFinalAssistantMessage,
  destinationPresentation,
  terminalFallbackAnswer,
} from "./sessionState";
import type { WorkbenchState } from "./useWorkbenchState";
import type { WorkbenchActions } from "./contracts";

export function createHistoryActions(
  state: WorkbenchState,
  getActions: () => WorkbenchActions,
): Pick<
  WorkbenchActions,
  | "refreshLiveHistory"
  | "clearRecentHistory"
  | "restoreRecentHistory"
  | "loadLiveSession"
> {
  const {
    setPayload,
    setInspectorTab,
    setRunStatus,
    setModelLabel,
    setModelProfile,
    models,
    isLive,
    isOffline,
    setIsSending,
    setActiveRunId,
    setViewedRunId,
    runGeneration,
    displayedRunId,
    historyGeneration,
    setLiveSessions,
    setHistoryLoading,
    setHistoryError,
    setHistoryClearConfirm,
    historyMutation,
    setHistoryMutation,
    setHistoryMutationError,
    setHistoryNotice,
    historyUndoToken,
    setHistoryUndoToken,
    historyClearButtonRef,
    historyUndoButtonRef,
    setDestinationImage,
    setDestinationImageLabel,
    setDestinationImageCredit,
    setRunProgress,
    setElapsedMs,
    setHistorySearch,
    runStartedAt,
    setReplyTarget,
    setPendingSections,
    setDockOpen,
    setDockTab,
  } = state;
  const refreshLiveHistory = async () => {
    const generation = ++historyGeneration.current;
    setHistoryLoading(true);
    try {
      let sessions: SessionRecord[] = [];
      let sessionsFailed = false;
      try {
        sessions = await api.listSessions({ limit: 50 });
      } catch {
        sessionsFailed = true;
      }
      let runs: RunRecord[] = [];
      try {
        runs = await api.listRuns({ limit: 100 });
      } catch {
        // Session summaries remain useful when the optional run index is unavailable.
      }
      const byId = new Map(
        sessions.map((session) => [session.session_id, session]),
      );
      // Fill gaps for sessions created by a run that has not reached the memory index yet.
      for (const run of runs) {
        if (!run.session_id) continue;
        const existing = byId.get(run.session_id);
        if (existing) {
          if (!existing.latest_run_id) {
            byId.set(run.session_id, {
              ...existing,
              latest_run_id: run.run_id,
              latest_status: run.status,
              latest_verification_status:
                run.verification_status ??
                existing.latest_verification_status ??
                null,
              title: existing.title || run.query,
              updated_at:
                existing.updated_at ?? run.ended_at ?? run.created_at ?? null,
            });
          } else if (
            !existing.latest_verification_status &&
            existing.latest_run_id === run.run_id &&
            run.verification_status
          ) {
            byId.set(run.session_id, {
              ...existing,
              latest_verification_status: run.verification_status,
            });
          }
          continue;
        }
        byId.set(run.session_id, {
          session_id: run.session_id,
          created_at: run.created_at ?? null,
          updated_at: run.ended_at ?? run.created_at ?? null,
          run_count: 1,
          latest_run_id: run.run_id,
          latest_status: run.status,
          latest_verification_status: run.verification_status ?? null,
          title: run.query,
        });
      }
      if (sessionsFailed && runs.length === 0)
        throw new Error("历史会话不可用");
      if (generation !== historyGeneration.current) return;
      setLiveSessions(Array.from(byId.values()).slice(0, 50));
      setHistoryError(false);
    } catch {
      if (generation === historyGeneration.current) setHistoryError(true);
    } finally {
      if (generation === historyGeneration.current) setHistoryLoading(false);
    }
  };

  const clearRecentHistory = async () => {
    if (!isLive || isOffline || historyMutation) return;
    setHistoryMutation("clear");
    setHistoryMutationError(null);
    historyGeneration.current += 1;
    try {
      const result = await api.clearHistory();
      setHistoryClearConfirm(false);
      setHistoryUndoToken(result.undo_token);
      setHistoryNotice(
        result.cleared_count > 0
          ? `已隐藏 ${result.cleared_count} 条最近对话，可撤销；源文件和记忆仍保留。`
          : "正在规划的对话已保留，暂无其他对话可隐藏。源文件和记忆仍保留。",
      );
      setHistorySearch("");
      setLiveSessions((sessions) =>
        sessions.filter((session) =>
          result.protected_session_ids.includes(session.session_id),
        ),
      );
      await refreshLiveHistory();
      window.requestAnimationFrame(() =>
        (result.undo_token
          ? historyUndoButtonRef
          : historyClearButtonRef
        ).current?.focus(),
      );
    } catch {
      setHistoryMutationError("未能确认隐藏结果，请检查连接后重试。");
    } finally {
      setHistoryMutation(null);
    }
  };

  const restoreRecentHistory = async () => {
    if (!isLive || isOffline || !historyUndoToken || historyMutation) return;
    setHistoryMutation("restore");
    setHistoryMutationError(null);
    historyGeneration.current += 1;
    try {
      const result = await api.restoreHistory(historyUndoToken);
      setHistoryUndoToken(null);
      setHistoryNotice(`已恢复 ${result.restored_count} 条最近对话`);
      await refreshLiveHistory();
      window.requestAnimationFrame(() =>
        historyClearButtonRef.current?.focus(),
      );
    } catch {
      setHistoryMutationError("恢复失败，请检查连接后再次撤销。");
    } finally {
      setHistoryMutation(null);
    }
  };

  const loadLiveSession = async (session: SessionRecord) => {
    const runId = session.latest_run_id;
    if (!runId || !isLive || isOffline) return;
    getActions().invalidatePendingWork();
    displayedRunId.current = runId;
    setIsSending(false);
    setActiveRunId(null);
    setReplyTarget(null);
    setPendingSections([]);
    setDockOpen(typeof window === "undefined" || window.innerWidth > 960);
    setPayload((current) => ({ ...current, itinerary: null, itineraryRunId: null, isCachedItinerary: false }));
    const generation = runGeneration.current;
    const historyRequest = ++historyGeneration.current;
    setHistoryLoading(true);
    try {
      let timeline: SessionTimelineResponse | null = null;
      try {
        timeline = await api.getSessionTimeline(session.session_id);
      } catch {
        timeline = null;
      }
      if (
        generation !== runGeneration.current ||
        historyRequest !== historyGeneration.current
      )
        return;

      if (timeline) {
        const latestSummary = timeline.runs[timeline.runs.length - 1];
        const profile = latestSummary?.model_profile;
        if (profile && models.some((option) => option.id === profile)) {
          setModelProfile(profile);
          setModelLabel(
            models.find((option) => option.id === profile)?.label ?? profile,
          );
        }
        const itinerary = normalizeAgentItinerary(timeline.itinerary);
        const targetRunId = timeline.latest_run_id || runId;
        const resolvedItineraryRunId = itinerary
          ? timeline.itinerary_run_id ?? [...timeline.runs].reverse().find((run) => run.has_itinerary)?.run_id ?? targetRunId
          : null;
        const rawItineraryStatus = itinerary
          ? timeline.itinerary_status ??
            timeline.runs.find((run) => run.run_id === resolvedItineraryRunId)?.status ??
            timeline.latest_status
          : timeline.latest_status;
        const nextStatus = statusFromApi(timeline.latest_status);
        const itineraryStatus = statusFromApi(rawItineraryStatus);
        const failedDraft = itinerary
          ? isFailedRunStatus(itineraryStatus)
          : isFailedRunStatus(nextStatus);
        const messages: ChatMessage[] = timeline.messages.map((message, index) => ({
          id: message.id || `history-${message.run_id}-${index}`,
          role: message.role,
          content: message.content,
          createdAt: formatSessionTime(message.created_at ?? session.updated_at),
          runId: message.run_id,
          ...(message.reply_to ? { replyTo: normalizeReplyTo(message.reply_to) } : {}),
        }));
        const destination =
          timeline.destination_hint || itinerary?.destination || "";
        const title = destination
          ? travelSessionTitle(
              timeline.title || latestSummary?.query || "",
              destination,
              itinerary?.days.length,
            )
          : timeline.title ||
            session.title?.trim() ||
            travelSessionTitle(
              latestSummary?.query ?? "",
              "",
              itinerary?.days.length,
            );
        rememberActiveSessionId(timeline.session_id);
        setPayload((current) => ({
          ...current,
          session: {
            ...current.session,
            id: timeline.session_id,
            title,
            preview: (latestSummary?.query ?? title).slice(0, 30) || current.session.preview,
            updatedAt: formatSessionTime(
              latestSummary?.ended_at ?? latestSummary?.created_at ?? session.updated_at,
            ),
            status: statusFromApi(timeline.latest_status),
          },
          messages,
          itinerary,
          itineraryStatus: itinerary ? itineraryStatus : null,
          itineraryRunId: resolvedItineraryRunId,
          events: timeline.events ?? [],
        }));
        const presentationRecord: RunRecord = {
          run_id: targetRunId,
          session_id: timeline.session_id,
          status: rawItineraryStatus,
          verification_status:
            (itinerary ? timeline.itinerary_verification_status : null) ??
            timeline.latest_verification_status ??
            null,
          query: latestSummary?.query ?? title,
          destination_hint: timeline.destination_hint,
          destination_images: timeline.destination_images,
          answer: latestSummary?.answer ?? "",
          itinerary: timeline.itinerary,
          issues: [],
          replay: false,
        };
        const presentation = destinationPresentation(presentationRecord, destination);
        setDestinationImage(presentation.image);
        setDestinationImageLabel(presentation.label);
        setDestinationImageCredit(presentation.credit);
        setRunStatus(nextStatus);
        setRunProgress(null);
        setElapsedMs(0);
        runStartedAt.current = null;
        setViewedRunId(targetRunId);
        setInspectorTab(failedDraft ? "sources" : "overview");
        if (
          ["queued", "running", "cancelling", "waiting_approval"].includes(
            timeline.latest_status,
          )
        ) {
          setDockTab("activity");
          const started = Date.parse(
            latestSummary?.started_at ?? latestSummary?.created_at ?? "",
          );
          runStartedAt.current = Number.isFinite(started) ? started : Date.now();
          setElapsedMs(Date.now() - runStartedAt.current);
          setIsSending(true);
          getActions().attachLiveRun(targetRunId, generation, timeline.events as TraceEvent[]);
        } else {
          setDockTab(itinerary && !failedDraft ? "itinerary" : "activity");
          setIsSending(false);
          setActiveRunId(null);
        }
        if (
          timeline.active_enrichment?.status === "running" &&
          timeline.active_enrichment.run_id
        ) {
          getActions().attachBackgroundEnrichment(
            timeline.active_enrichment.run_id,
            timeline.active_enrichment,
          );
        }
        return;
      }

      const record = await api.getRun(runId);
      let itineraryValue = record.itinerary;
      if (!itineraryValue) {
        try {
          itineraryValue = await api.getItinerary(runId);
        } catch {
          // A running or failed run may not have a structured itinerary yet.
        }
      }
      if (
        generation !== runGeneration.current ||
        historyRequest !== historyGeneration.current
      )
        return;
      if (
        record.model_profile &&
        models.some((option) => option.id === record.model_profile)
      ) {
        setModelProfile(record.model_profile);
        setModelLabel(
          models.find((option) => option.id === record.model_profile)?.label ??
            record.model_profile,
        );
      }
      const itinerary = normalizeAgentItinerary(itineraryValue);
      const sessionId = record.session_id ?? session.session_id;
      rememberActiveSessionId(sessionId);
      const query = record.query.trim();
      const title = travelSessionTitle(
        query,
        record.destination_hint || itinerary?.destination || "",
        itinerary?.days.length,
      );
      const messages: ChatMessage[] = (record.messages ?? []).map(
        (message, index) => ({
          id: `history-${runId}-${index}`,
          role: message.role,
          content: message.content,
          createdAt: formatSessionTime(record.ended_at ?? session.updated_at),
          runId,
          ...(message.role === "user" && index === 0 && record.reply_to
            ? { replyTo: normalizeReplyTo(record.reply_to) }
            : {}),
        }),
      );
      if (messages.length === 0) {
        if (query)
          messages.push({
            id: `history-user-${runId}`,
            role: "user",
            content: query,
            createdAt: formatSessionTime(
              record.created_at ?? session.created_at,
            ),
            runId,
            ...(record.reply_to ? { replyTo: normalizeReplyTo(record.reply_to) } : {}),
          });
      }
      const messagesWithAnswer = appendFinalAssistantMessage(
        messages,
        terminalFallbackAnswer(record),
        runId,
        formatSessionTime(record.ended_at ?? session.updated_at),
      );
      const nextRunStatus = statusFromApi(record.status);
      setPayload((current) => ({
        ...current,
        session: {
          ...current.session,
          id: sessionId,
          title,
          preview: query.slice(0, 30) || current.session.preview,
          updatedAt: formatSessionTime(record.ended_at ?? session.updated_at),
          status: nextRunStatus,
        },
        messages: messagesWithAnswer,
        itinerary,
        itineraryStatus: itinerary ? nextRunStatus : null,
        itineraryRunId: itinerary ? runId : null,
        events: record.events ?? [],
      }));
      const destination =
        record.destination_hint || itinerary?.destination || "";
      const presentation = destinationPresentation(record, destination);
      setDestinationImage(presentation.image);
      setDestinationImageLabel(presentation.label);
      setDestinationImageCredit(presentation.credit);
      const failedRunDraft = isFailedRunStatus(nextRunStatus);
      setRunStatus(nextRunStatus);
      setRunProgress(null);
      setElapsedMs(0);
      runStartedAt.current = null;
      setViewedRunId(runId);
      setInspectorTab(failedRunDraft ? "sources" : "overview");
      if (
        ["queued", "running", "cancelling", "waiting_approval"].includes(
          record.status,
        )
      ) {
        setDockTab("activity");
        const started = Date.parse(
          record.started_at ?? record.created_at ?? "",
        );
        runStartedAt.current = Number.isFinite(started) ? started : Date.now();
        setElapsedMs(Date.now() - runStartedAt.current);
        setIsSending(true);
        getActions().attachLiveRun(runId, generation, record.events);
      } else {
        setDockTab(itinerary && !failedRunDraft ? "itinerary" : "activity");
        setIsSending(false);
        setActiveRunId(null);
      }
    } catch {
      if (historyRequest === historyGeneration.current) setHistoryError(true);
    } finally {
      if (historyRequest === historyGeneration.current)
        setHistoryLoading(false);
    }
  };
  return {
    refreshLiveHistory,
    clearRecentHistory,
    restoreRecentHistory,
    loadLiveSession,
  };
}
