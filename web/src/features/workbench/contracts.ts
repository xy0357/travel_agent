import type { InspectorTab } from "../../components/TripDetails";
import type { RunRecord, SessionRecord } from "../../lib/api";
import type { BackgroundEnrichmentState, ReplyReference, TraceEvent } from "../../types";

export interface WorkbenchActions {
  rotateScenery(): void;
  refreshModels(): void;
  invalidatePendingWork(): void;
  refreshLiveHistory(): Promise<void>;
  clearRecentHistory(): Promise<void>;
  restoreRecentHistory(): Promise<void>;
  loadLiveSession(session: SessionRecord): Promise<void>;
  finishLiveRun(
    record: RunRecord,
    unsubscribe: () => void,
    generation: number,
  ): Promise<void>;
  attachLiveRun(
    runId: string,
    generation: number,
    initialEvents?: TraceEvent[],
  ): void;
  attachBackgroundEnrichment(
    runId: string,
    initial: BackgroundEnrichmentState,
  ): void;
  retryBackgroundEnrichment(persona: "点点" | "小红书", runId?: string): Promise<void>;
  sendMessage(
    requestText?: string,
    options?: { replyToOverride?: ReplyReference | null; adoptKeys?: string[] },
  ): Promise<void>;
  adoptToolCard(ref: ReplyReference, prompt: string): Promise<void>;
  quickEditItinerary(prompt: string): Promise<void>;
  undoRunChange(runId?: string): Promise<void>;
  replanDayFromNow(
    input: { dayIndex: number; currentTime?: string; skipTitles?: string[]; reason?: string },
    runId?: string,
  ): Promise<void>;
  locateChatEvidence(target: { callId?: string; persona?: string }): void;
  replyToToolCard(ref: ReplyReference): void;
  insertMention(mention: string): void;
  cancelRun(): Promise<void>;
  replayCurrentRun(): Promise<void>;
  toggleLiveMode(): void;
  newSession(): void;
  selectIdea(prompt: string): void;
  openItinerary(
    tab?: InspectorTab,
    options?: { portable?: boolean; mapEntryId?: string | null },
  ): void;
  loadOfflineTrip(tripId: string, options?: { portable?: boolean }): void;
}
