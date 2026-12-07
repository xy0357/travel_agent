import type {
  AdoptedTrain,
  BackgroundEnrichmentState,
  GeoPoint,
  GroupMediationPlan,
  GuideHighlight,
  Itinerary,
  ItineraryDiff,
  ParsedPasteResponse,
  ReplyReference,
  RouteProximityBadge,
  RunStatus,
  ToolCard,
  ToolCardItem,
  TraceEvent,
  UserMemory,
} from "../types";
import { normalizeAgentItinerary } from "./normalize.ts";
import type { WorkspaceDocument, WorkspaceState } from "./workspace.ts";

export function safeHttpUrl(raw: unknown): string | undefined {
  if (typeof raw !== "string") return undefined;
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : undefined;
  } catch {
    return undefined;
  }
}

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export interface CreateRunRequest {
  query?: string;
  sessionId?: string;
  modelProfile?: string;
  maxSteps?: number;
  replay?: string;
  retryRunId?: string;
  replyTo?: ReplyReference;
  skipMemory?: boolean;
  deepResearch?: boolean;
}

export type NearbyPoiCategory = "food" | "cafe" | "indoor" | "convenience";

export interface NearbyPoiItem {
  id: string;
  name: string;
  address: string;
  category: NearbyPoiCategory;
  distance_m: number;
  geo: GeoPoint;
  coordinate_system: "GCJ-02" | "WGS84";
  source: "amap" | "osm" | "fallback";
  type_label: string;
}

export interface NearbySearchResponse {
  ok: boolean;
  source: "amap" | "osm" | "fallback";
  category: NearbyPoiCategory;
  radius_m: number;
  items: NearbyPoiItem[];
  degraded_note?: string;
}

export interface UndoRunResponse {
  run_id: string;
  session_id: string;
  itinerary: Itinerary | null;
  diff: ItineraryDiff | null;
}

export interface SteerRunRequest {
  query: string;
  replyTo?: ReplyReference;
  modelProfile?: string;
}

export interface SteerRunResponse {
  steered: boolean;
  previousRunId: string;
  pendingSections: string[];
  ackMessage: string;
  run: RunRecord;
}

export interface ModelOption {
  id: string;
  label: string;
  model: string;
  configured: boolean;
}

export interface RuntimeLlmProfile {
  id: string;
  label: string;
  provider: "openai_compat" | "ollama";
  model: string;
  base_url: string;
  default_base_url?: string;
  enabled: boolean;
  builtin: boolean;
  configured: boolean;
  api_key_configured: boolean;
}

export interface RuntimeToolsConfig {
  amap: {
    enabled: boolean;
    api_key_configured: boolean;
    js_api_key_configured: boolean;
    js_security_code_configured: boolean;
  };
  guide_search: {
    enabled: boolean;
    bocha_api_key_configured: boolean;
    tavily_api_key_configured: boolean;
  };
  flyai: {
    enabled: boolean;
    api_key_configured: boolean;
  };
  rollinggo: {
    enabled: boolean;
    url: string;
    api_key_configured: boolean;
  };
  amadeus: {
    enabled: boolean;
    environment: "test" | "production";
    api_key_configured: boolean;
    api_secret_configured: boolean;
  };
  open_meteo: {
    enabled: boolean;
    api_url: string;
  };
  rail: { enabled: boolean };
  osm: { enabled: boolean };
  rednote: {
    enabled: boolean;
    cdp_endpoint: string;
  };
  diandian: {
    enabled: boolean;
    profile: string;
  };
}

export interface RuntimeSettingsResponse {
  revision?: string;
  desktop_mode: boolean;
  editable: boolean;
  llm: {
    default_profile: string;
    fallback_enabled: boolean;
    profiles: RuntimeLlmProfile[];
  };
  tools: RuntimeToolsConfig;
}

export interface RuntimeSettingsUpdatePayload {
  revision?: string;
  llm?: {
    default_profile?: string;
    fallback_enabled?: boolean;
    profiles?: Array<{
      id: string;
      label: string;
      provider: "openai_compat" | "ollama";
      model: string;
      base_url: string;
      enabled: boolean;
      api_key?: string;
      clear_api_key?: boolean;
    }>;
  };
  tools?: Record<string, unknown>;
}

export interface LlmTestRequest {
  profile_id?: string;
  provider: "openai_compat" | "ollama";
  base_url: string;
  model: string;
  api_key?: string;
}

export interface LlmTestResponse {
  ok: boolean;
  latency_ms: number;
  message: string;
  installed_models?: string[];
  model_found?: boolean;
}

export type CapabilityStatus = "ready" | "configured" | "degraded" | "unavailable" | "unknown";

export interface CapabilityModule {
  id: string;
  label: string;
  configured: boolean | null;
  reachable: boolean | null;
  status: CapabilityStatus;
  reason: string;
  last_checked: string;
  details: Record<string, unknown> & {
    recovery_hint?: string;
    last_query?: CapabilityQueryStatus | null;
    last_detail?: CapabilityQueryStatus | null;
  };
}

export interface CapabilityQueryStatus {
  attempted_at: string;
  protocol_status: "success" | "failed" | "timeout" | "auth_required" | "access_restricted";
  content_status: "pending" | "failed" | "timeout" | "auth_required" | "access_restricted" | "empty" | "returned";
  error_code: string;
}

export interface CapabilitiesResponse {
  checked_at: string;
  modules: CapabilityModule[];
}

export interface UsageModelStat {
  model: string;
  runs: number;
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens: number;
  total_tokens: number;
  estimated_cost_cny: number | null;
  is_free_or_local: boolean;
}

export interface UsageRunItem {
  run_id: string;
  query: string;
  destination_hint: string;
  created_at: string;
  status: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens: number;
  total_tokens: number;
  estimated_cost_cny: number | null;
}

export interface UsageSummaryResponse {
  total_runs: number;
  runs_with_usage: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_cached_tokens: number;
  total_tokens: number;
  cache_hit_rate: number;
  estimated_cost_cny: number | null;
  unpriced_tokens: number;
  pricing_note: string;
  by_model: UsageModelStat[];
  recent_runs: UsageRunItem[];
  external_quotas?: {
    flyai?: { period: string; period_key: string; used: number; limit: number; remaining: number };
    tavily?: { period: string; period_key: string; used: number; limit: number; remaining: number };
  };
}

export interface FxRatesResponse {
  base: string;
  source: "live_reference" | "static_fallback";
  updated_at: string;
  disclaimer: string;
  rates: Record<string, { unit_base: number; cny_per_base: number; source?: "live_reference" | "static_fallback"; updated_at?: string | null }>;
}

export interface PersistedMessage {
  role: "user" | "assistant";
  content: string;
}

export interface TimelineRunSummary {
  run_id: string;
  status: string;
  verification_status?: string | null;
  query: string;
  answer: string;
  error?: string | null;
  model_profile?: string | null;
  created_at: string;
  started_at?: string | null;
  ended_at?: string | null;
  has_itinerary: boolean;
  reply_to?: Record<string, unknown>;
}

export interface TimelineMessageRecord {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
  run_id: string;
  reply_to?: Record<string, unknown>;
}

export interface SessionTimelineResponse {
  itinerary_run_id?: string | null;
  itinerary_status?: string | null;
  itinerary_verification_status?: string | null;
  session_id: string;
  title: string;
  run_count: number;
  latest_run_id: string;
  latest_status: string;
  latest_verification_status?: string | null;
  destination_hint?: string;
  destination_images?: string[];
  itinerary: unknown;
  runs: TimelineRunSummary[];
  messages: TimelineMessageRecord[];
  events: TraceEvent[];
  active_enrichment?: BackgroundEnrichmentState | null;
}

export interface RunRecord {
  run_id: string;
  session_id: string | null;
  status: string;
  verification_status?: string | null;
  query: string;
  destination_hint?: string;
  answer: string;
  itinerary: unknown;
  issues: string[];
  replay: boolean;
  deep_research?: boolean;
  model_profile?: string | null;
  created_at?: string | null;
  started_at?: string | null;
  ended_at?: string | null;
  error?: string | null;
  messages?: PersistedMessage[];
  events?: TraceEvent[];
  destination_images?: string[];
  reply_to?: Record<string, unknown>;
  background_enrichment?: BackgroundEnrichmentState | null;
}

/** Persisted session summary returned by GET /api/sessions. */
export interface SessionRecord {
  session_id: string;
  user_id?: string;
  created_at?: string | null;
  updated_at?: string | null;
  run_count?: number;
  latest_run_id?: string | null;
  latest_status?: string | null;
  latest_verification_status?: string | null;
  title?: string;
  destination?: string | null;
  days?: number | null;
}

export interface DateInsightEntry {
  name: string;
  date: string;
}

export interface WorkdayAdjustmentEntry {
  date: string;
  note: string;
}

export interface DateInsights {
  peak_level: "holiday" | "peak_season" | "weekend" | "normal";
  holidays: DateInsightEntry[];
  workday_adjustments: WorkdayAdjustmentEntry[];
  crowd_tips: string[];
  summary: string;
}

export interface BookingAlert {
  id: string;
  name: string;
  day_index: number;
  visit_date: string;
  advance_days: number;
  release_time: string;
  book_on_date: string;
  days_until_release: number;
  urgent: boolean;
  closed_conflict: boolean;
  status_label: string;
  channel: string;
}

export interface LodgingHotelOption {
  name: string;
  star?: string;
  nearby_poi?: string;
  address?: string;
  price_cny?: number | null;
  distance_to_centroid_km?: number | null;
  url?: string;
}

export interface LodgingAdvice {
  destination: string;
  centroid: { lng: number; lat: number } | null;
  anchor_name: string;
  sight_count: number;
  avg_distance_km: number;
  max_distance_km: number;
  commute_saved_min_per_day: number;
  recommendation: string;
  hotels: LodgingHotelOption[];
}

export interface TransportComparisonOption {
  mode: "rail" | "flight" | "driving";
  label: string;
  sample?: string;
  line_haul_min: number;
  buffer_min: number;
  door_to_door_min: number;
  line_haul_label: string;
  door_to_door_label: string;
  cost_cny?: number | null;
  verified: boolean;
  note?: string;
}

export interface TransportComparison {
  origin: string;
  destination: string;
  departure_date?: string | null;
  has_flight_quote: boolean;
  recommended_mode: "rail" | "flight" | "driving";
  verdict: string;
  options: TransportComparisonOption[];
}

export interface RunInsightsResponse {
  run_id: string;
  date_insights: DateInsights;
  booking_alerts: BookingAlert[];
  lodging_advice: LodgingAdvice | null;
  transport_comparison: TransportComparison | null;
}

export interface RunApi {
  listModels(): Promise<{ default_profile: string; models: ModelOption[] }>;
  getCapabilities(profileId?: string): Promise<CapabilitiesResponse>;
  getRuntimeSettings(): Promise<RuntimeSettingsResponse>;
  saveRuntimeSettings(
    payload: RuntimeSettingsUpdatePayload,
  ): Promise<{ settings: RuntimeSettingsResponse; default_profile: string; models: ModelOption[]; tools_activation?: "ready" | "deferred" }>;
  testLlmConnection(payload: LlmTestRequest): Promise<LlmTestResponse>;
  createRun(request: CreateRunRequest): Promise<{ runId: string; sessionId: string | null }>;
  listSessions(options?: { userId?: string; limit?: number }): Promise<SessionRecord[]>;
  listRuns(options?: { limit?: number }): Promise<RunRecord[]>;
  clearHistory(): Promise<{ cleared_count: number; undo_token: string | null; protected_session_ids: string[] }>;
  restoreHistory(undoToken: string): Promise<{ restored_count: number }>;
  getRun(runId: string): Promise<RunRecord>;
  getRunInsights(runId: string): Promise<RunInsightsResponse>;
  getSessionTimeline(sessionId: string): Promise<SessionTimelineResponse>;
  getItinerary(runId: string): Promise<unknown>;
  patchItinerary(
    runId: string,
    patch: {
      title?: string;
      item_updates?: Array<{ day_index: number; item_index: number; tips: string }>;
    },
  ): Promise<unknown>;
  getWorkspace(runId: string, signal?: AbortSignal): Promise<WorkspaceState>;
  putWorkspace(
    runId: string,
    payload: { revision: number; document: WorkspaceDocument },
    signal?: AbortSignal,
  ): Promise<WorkspaceState>;
  exportItineraryUrl(
    runId: string,
    format: "markdown" | "ics" | "booking-ics" | "html",
    options?: { includeBooking?: boolean },
  ): string;
  destinationImage(destination: string): string;
  cancelRun(runId: string): Promise<void>;
  steerRun(runId: string, request: SteerRunRequest): Promise<SteerRunResponse>;
  subscribeRun(runId: string, onEvent: (event: TraceEvent) => void, onError?: () => void): () => void;
  subscribeEnrichment(
    runId: string,
    onEvent: (event: TraceEvent) => void,
    onDone?: () => void,
    onConnectionChange?: (connected: boolean) => void,
  ): () => void;
  retryEnrichment(runId: string, persona: "点点" | "小红书"): Promise<{ run_id: string; background_enrichment?: BackgroundEnrichmentState }>;
  undoRun(runId: string): Promise<UndoRunResponse>;
  replanFromNow(
    runId: string,
    payload: {
      day_index: number;
      current_time?: string;
      skip_titles?: string[];
      reason?: string;
    },
  ): Promise<{
    run_id: string;
    session_id: string | null;
    itinerary: Itinerary | null;
    diff: ItineraryDiff | null;
    summary: string;
    kept_past: string[];
    kept_upcoming: string[];
    dropped: string[];
    compressed: string[];
    now_clock: string;
  }>;
  listMemories(): Promise<UserMemory[]>;
  createMemory(content: string, category?: string): Promise<UserMemory>;
  deleteMemory(memoryId: string): Promise<void>;
  getUsageSummary(limit?: number): Promise<UsageSummaryResponse>;
  getFxRates(refresh?: boolean): Promise<FxRatesResponse>;
  resolveCardProximity(
    runId: string,
    items: { id: string; title: string; subtitle?: string; detail?: string }[],
  ): Promise<{ proximities: Record<string, RouteProximityBadge> }>;
  parsePaste(payload: {
    mode?: "auto" | "booking_text" | "booking_image" | "rednote_share";
    text?: string;
    image_data_url?: string;
    destination?: string;
    run_id?: string;
    model_profile?: string;
  }): Promise<ParsedPasteResponse>;
  mediateGroup(payload: {
    text?: string;
    members?: { role: string; preferences: string; constraints?: string[] }[];
    destination?: string;
    days?: number;
  }): Promise<{ ok: boolean; mediation?: GroupMediationPlan | null; message?: string }>;
  searchNearby(payload: {
    lat: number;
    lng: number;
    category: NearbyPoiCategory;
    radius_m?: number;
    city?: string;
    destination?: string;
  }): Promise<NearbySearchResponse>;
}

const serializeReplyTo = (ref?: ReplyReference) => {
  if (!ref) return undefined;
  return {
    ...(ref.callId ? { call_id: ref.callId } : {}),
    ...(ref.tool ? { tool: ref.tool } : {}),
    ...(ref.persona ? { persona: ref.persona } : {}),
    summary: ref.summary,
    ...(ref.itemLabel ? { item_label: ref.itemLabel } : {}),
    ...(ref.cardType ? { card_type: ref.cardType } : {}),
  };
};

export function canonicalWorkspaceKey(
  sessionId?: string | null,
  runId?: string | null,
): string | null {
  const cleanSession = typeof sessionId === "string" ? sessionId.trim() : "";
  if (cleanSession) return `session:${cleanSession}`;
  const cleanRun = typeof runId === "string" ? runId.trim() : "";
  return cleanRun || null;
}

export function enrichmentDedupKey(
  projected: Pick<TraceEvent, "kind" | "callId" | "tool" | "mode" | "label" | "detail">,
): string {
  return JSON.stringify([
    projected.kind,
    projected.callId ?? "",
    projected.tool ?? "",
    projected.mode ?? "",
    projected.label,
    projected.detail ?? "",
  ]);
}

export function computeItineraryReadOnly({
  isOffline,
  isCachedItinerary,
  isReplayItinerary,
}: {
  isOffline?: boolean;
  isCachedItinerary?: boolean;
  isReplayItinerary?: boolean;
}): boolean {
  return Boolean(isOffline || isCachedItinerary || isReplayItinerary);
}

export function shouldAutoSaveOfflineTrip({
  publicMode,
  itineraryReadOnly,
  isReplayItinerary,
  targetRunId,
  itineraryStatus,
  itinerary,
}: {
  publicMode: boolean | null;
  itineraryReadOnly: boolean;
  isReplayItinerary?: boolean;
  targetRunId?: string | null;
  itineraryStatus?: RunStatus | null;
  itinerary?: Itinerary | null;
}): boolean {
  if (
    publicMode !== false ||
    itineraryReadOnly ||
    isReplayItinerary ||
    !targetRunId ||
    !itinerary ||
    !itinerary.days?.length
  ) {
    return false;
  }
  return !["failed", "timeout", "cancelled", "max_steps", "loop_detected", "replan_limit", "budget", "budget_exceeded"].includes(
    String(itineraryStatus ?? ""),
  );
}

const json = async <T>(input: RequestInfo, init?: RequestInit): Promise<T> => {
  const response = await fetch(input, { headers: { "Content-Type": "application/json" }, ...init });
  if (!response.ok) {
    let code = `HTTP_${response.status}`;
    let message = `API ${response.status}`;
    try {
      const body = (await response.json()) as Record<string, unknown>;
      if (body && typeof body === "object") {
        const err = body.error;
        if (err && typeof err === "object" && !Array.isArray(err)) {
          const errObj = err as Record<string, unknown>;
          if (typeof errObj.code === "string" && errObj.code.trim()) code = errObj.code.trim();
          if (typeof errObj.message === "string" && errObj.message.trim()) message = errObj.message.trim();
        } else if (typeof body.detail === "string" && body.detail.trim()) {
          message = body.detail.trim();
        } else if (typeof body.message === "string" && body.message.trim()) {
          message = body.message.trim();
        }
      }
    } catch {
      /* Keep fallback status/message on non-JSON error responses. */
    }
    throw new ApiError(response.status, code, message);
  }
  return response.json() as Promise<T>;
};

/** HTTP/SSE adapter. Keep credentials on the server; the browser only sees projected events. */
export const api: RunApi = {
  listModels: () => json<{ default_profile: string; models: ModelOption[] }>("/api/models"),
  getCapabilities: (profileId?: string) => json<CapabilitiesResponse>(
    `/api/capabilities${profileId ? `?profile_id=${encodeURIComponent(profileId)}` : ""}`,
  ),
  getRuntimeSettings: () => json<RuntimeSettingsResponse>("/api/settings"),
  saveRuntimeSettings: (payload) =>
    json<{ settings: RuntimeSettingsResponse; default_profile: string; models: ModelOption[]; tools_activation?: "ready" | "deferred" }>(
      "/api/settings",
      { method: "PUT", body: JSON.stringify(payload) },
    ),
  testLlmConnection: (payload) =>
    json<LlmTestResponse>("/api/settings/test-llm", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  clearHistory: () => json("/api/sessions/clear", { method: "POST", body: "{}" }),
  restoreHistory: (undoToken) => json("/api/sessions/restore", { method: "POST", body: JSON.stringify({ undo_token: undoToken }) }),
  createRun: async (request) => {
    const body = request.replay
      ? { replay: request.replay }
      : {
          query: request.query,
          session_id: request.sessionId,
          model_profile: request.modelProfile,
          max_steps: request.maxSteps,
          retry_run_id: request.retryRunId,
          ...(request.replyTo ? { reply_to: serializeReplyTo(request.replyTo) } : {}),
          ...(request.skipMemory ? { skip_memory: true } : {}),
          ...(request.deepResearch ? { deep_research: true } : {}),
        };
    const record = await json<RunRecord>("/api/runs", {
      method: "POST",
      body: JSON.stringify(body),
    });
    return { runId: record.run_id, sessionId: record.session_id };
  },
  steerRun: async (runId, request) => {
    const raw = await json<{
      steered?: boolean;
      previous_run_id?: string;
      pending_sections?: string[];
      ack_message?: string;
      run: RunRecord;
    }>(`/api/runs/${encodeURIComponent(runId)}/steer`, {
      method: "POST",
      body: JSON.stringify({
        query: request.query,
        ...(request.modelProfile ? { model_profile: request.modelProfile } : {}),
        ...(request.replyTo ? { reply_to: serializeReplyTo(request.replyTo) } : {}),
      }),
    });
    return {
      steered: Boolean(raw.steered),
      previousRunId: raw.previous_run_id ?? runId,
      pendingSections: Array.isArray(raw.pending_sections) ? raw.pending_sections : [],
      ackMessage: raw.ack_message ?? "",
      run: raw.run,
    };
  },
  listSessions: async (options = {}) => {
    const params = new URLSearchParams();
    if (options.limit !== undefined) params.set("limit", String(options.limit));
    const suffix = params.toString() ? `?${params.toString()}` : "";
    const response = await json<{ sessions?: unknown }>(`/api/sessions${suffix}`);
    if (!Array.isArray(response.sessions)) return [];
    return response.sessions.flatMap((value) => {
      if (!value || typeof value !== "object" || Array.isArray(value)) return [];
      const raw = value as Record<string, unknown>;
      const sessionId = typeof raw.session_id === "string" ? raw.session_id : typeof raw.sessionId === "string" ? raw.sessionId : "";
      if (!sessionId) return [];
      return [{
        session_id: sessionId,
        user_id: typeof raw.user_id === "string" ? raw.user_id : typeof raw.userId === "string" ? raw.userId : undefined,
        created_at: typeof raw.created_at === "string" ? raw.created_at : typeof raw.createdAt === "string" ? raw.createdAt : null,
        updated_at: typeof raw.updated_at === "string" ? raw.updated_at : typeof raw.updatedAt === "string" ? raw.updatedAt : null,
        run_count: typeof raw.run_count === "number" ? raw.run_count : typeof raw.runCount === "number" ? raw.runCount : undefined,
        latest_run_id: typeof raw.latest_run_id === "string" ? raw.latest_run_id : typeof raw.latestRunId === "string" ? raw.latestRunId : null,
        latest_status: typeof raw.latest_status === "string" ? raw.latest_status : typeof raw.latestStatus === "string" ? raw.latestStatus : null,
        latest_verification_status:
          typeof raw.latest_verification_status === "string"
            ? raw.latest_verification_status
            : typeof raw.latestVerificationStatus === "string"
              ? raw.latestVerificationStatus
              : null,
        title: typeof raw.title === "string" ? raw.title : undefined,
        destination: typeof raw.destination === "string" ? raw.destination : null,
        days: typeof raw.days === "number" ? raw.days : null,
      }];
    });
  },
  listRuns: async (options = {}) => {
    const params = new URLSearchParams();
    if (options.limit !== undefined) params.set("limit", String(options.limit));
    const suffix = params.toString() ? `?${params.toString()}` : "";
    const response = await json<{ runs?: unknown }>(`/api/runs${suffix}`);
    if (!Array.isArray(response.runs)) return [];
    return response.runs.filter((value): value is RunRecord => Boolean(value && typeof value === "object" && !Array.isArray(value)));
  },
  getRun: async (runId) => {
    const record = await json<RunRecord>(`/api/runs/${encodeURIComponent(runId)}`);
    return {
      ...record,
      messages: Array.isArray(record.messages)
        ? record.messages.filter(
            (message): message is PersistedMessage =>
              Boolean(
                message &&
                  (message.role === "user" || message.role === "assistant") &&
                  typeof message.content === "string",
              ),
          )
        : [],
      events: Array.isArray(record.events)
        ? record.events.flatMap((event) => {
            const rawKind = (event as unknown as Record<string, unknown>)?.event;
            if (
              !event ||
              typeof event !== "object" ||
              event.kind === "answer_delta" ||
              event.kind === "thinking_delta" ||
              rawKind === "answer_delta" ||
              rawKind === "thinking_delta"
            ) {
              return [];
            }
            return [projectEvent(event as unknown as Record<string, unknown>)];
          })
        : [],
    };
  },
  getSessionTimeline: async (sessionId: string): Promise<SessionTimelineResponse> => {
    const timeline = await json<SessionTimelineResponse>(
      `/api/sessions/${encodeURIComponent(sessionId)}/timeline`,
    );
    if (
      !timeline ||
      typeof timeline !== "object" ||
      !Array.isArray(timeline.runs) ||
      timeline.runs.length === 0 ||
      !timeline.latest_run_id
    ) {
      throw new Error("INVALID_TIMELINE");
    }
    const rawTimeline = timeline as SessionTimelineResponse & {
      latestVerificationStatus?: string | null;
    };
    return {
      ...timeline,
      latest_verification_status:
        typeof rawTimeline.latest_verification_status === "string"
          ? rawTimeline.latest_verification_status
          : typeof rawTimeline.latestVerificationStatus === "string"
            ? rawTimeline.latestVerificationStatus
            : null,
      messages: Array.isArray(timeline.messages)
        ? timeline.messages.filter(
            (message): message is TimelineMessageRecord =>
              Boolean(
                message &&
                  (message.role === "user" || message.role === "assistant") &&
                  typeof message.content === "string",
              ),
          )
        : [],
      events: Array.isArray(timeline.events)
        ? timeline.events.flatMap((event) => {
            const rawKind = (event as unknown as Record<string, unknown>)?.event;
            if (
              !event ||
              typeof event !== "object" ||
              event.kind === "answer_delta" ||
              event.kind === "thinking_delta" ||
              rawKind === "answer_delta" ||
              rawKind === "thinking_delta"
            ) {
              return [];
            }
            return [projectEvent(event as unknown as Record<string, unknown>)];
          })
        : [],
    };
  },
  getItinerary: (runId) => json<unknown>(`/api/runs/${encodeURIComponent(runId)}/itinerary`),
  patchItinerary: (runId, patch) =>
    json<unknown>(`/api/runs/${encodeURIComponent(runId)}/itinerary`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  getWorkspace: (runId, signal) =>
    json<WorkspaceState>(`/api/runs/${encodeURIComponent(runId)}/workspace`, { signal }),
  putWorkspace: (runId, payload, signal) =>
    json<WorkspaceState>(`/api/runs/${encodeURIComponent(runId)}/workspace`, {
      method: "PUT",
      body: JSON.stringify(payload),
      signal,
    }),
  getRunInsights: (runId) =>
    json<RunInsightsResponse>(`/api/runs/${encodeURIComponent(runId)}/insights`),
  exportItineraryUrl: (runId, format, options) => {
    const base = `/api/runs/${encodeURIComponent(runId)}/export/${format}`;
    if (format === "ics" && options?.includeBooking) {
      return `${base}?include_booking=1`;
    }
    return base;
  },
  destinationImage: (destination: string) =>
    `/api/destination-image?destination=${encodeURIComponent(destination.trim())}`,
  cancelRun: async (runId) => {
    await json(`/api/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
  },
  subscribeRun: (runId, onEvent, onError) => {
    const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
    const eventNames = [
      "run_start", "plan_created", "plan_step_update", "context_assembled", "tools_trimmed",
      "llm_request", "llm_attempt", "llm_response", "llm_reasoning", "thinking_delta",
      "tool_call", "tool_result", "coverage_check", "guard_trigger", "replan", "dependency_warning",
      "memory_loaded", "memory_hit", "memory_persisted", "memory_write_scheduled", "memory_write",
      "output_validated", "steer_received", "agent_progress", "itinerary_diff",
      "run_progress", "run_heartbeat", "run_end",
      "answer_delta", "model_fallback", "map_preview",
    ];
    const handleEvent = (message: MessageEvent<string>) => {
      try {
        const raw = JSON.parse(message.data) as Record<string, unknown>;
        const projected = projectEvent(raw);
        const isSyntheticEnd = projected.kind === "run_end" && Boolean(raw.synthetic);
        if (
          message.lastEventId &&
          projected.kind !== "run_progress" &&
          projected.kind !== "run_heartbeat" &&
          !isSyntheticEnd
        ) {
          projected.sseId = message.lastEventId;
        }
        onEvent(projected);
      } catch {
        onError?.();
      }
    };
    eventNames.forEach((eventName) => source.addEventListener(eventName, handleEvent));
    source.onerror = () => onError?.();
    return () => {
      eventNames.forEach((eventName) => source.removeEventListener(eventName, handleEvent));
      source.close();
    };
  },
  subscribeEnrichment: (runId, onEvent, onDone, onConnectionChange) => {
    const eventNames = ["tool_call", "tool_result", "agent_progress", "run_progress"];
    const maxRetries = 4;
    const slowPollAfter = 15;
    let closed = false;
    let source: EventSource | null = null;
    let retryCount = 0;
    let pollCount = 0;
    let retryTimer: ReturnType<typeof setTimeout> | undefined;
    let pollTimer: ReturnType<typeof setTimeout> | undefined;
    const seenKeys = new Set<string>();

    const emitOnce = (projected: TraceEvent) => {
      const key = enrichmentDedupKey(projected);
      if (projected.kind !== "run_progress" && seenKeys.has(key)) return;
      if (projected.kind !== "run_progress") seenKeys.add(key);
      onEvent(projected);
    };

    const closeSource = () => {
      if (!source) return;
      eventNames.forEach((eventName) => source?.removeEventListener(eventName, handleEvent));
      source.close();
      source = null;
    };

    const stop = () => {
      if (closed) return;
      closed = true;
      if (retryTimer !== undefined) clearTimeout(retryTimer);
      if (pollTimer !== undefined) clearTimeout(pollTimer);
      closeSource();
    };

    const finish = () => {
      if (closed) return;
      stop();
      onDone?.();
    };

    const handleEvent = (message: MessageEvent<string>) => {
      if (closed) return;
      try {
        const raw = JSON.parse(message.data) as Record<string, unknown>;
        const projected = projectEvent(raw);
        if (message.lastEventId && projected.kind !== "run_progress") projected.sseId = message.lastEventId;
        emitOnce(projected);
        if (projected.mode === "background_enrichment_done") {
          finish();
        }
      } catch {
        // Ignore single malformed SSE chunk without permanently aborting stream.
      }
    };

    const checkRunSnapshot = async (): Promise<boolean> => {
      try {
        const record = await api.getRun(runId);
        if (closed) return true;
        const status = record.background_enrichment?.status;
        const terminal = status === "done" || status === "cancelled";
        for (const ev of record.events ?? []) {
          if (ev.mode === "background_enrichment" || (terminal && ev.mode === "background_enrichment_done")) {
            emitOnce(ev);
          }
        }
        if (terminal) {
          finish();
          return true;
        }
      } catch {
        /* Transient poll error; caller decides next backoff or retry. */
      }
      return false;
    };

    const schedulePoll = () => {
      if (closed) return;
      pollCount += 1;
      const slowPoll = pollCount > slowPollAfter;
      pollTimer = setTimeout(() => {
        void checkRunSnapshot().then((done) => {
          if (done || closed) return;
          if (slowPoll) connect();
          else schedulePoll();
        });
      }, slowPoll ? 15_000 : 4_000);
    };

    const connect = () => {
      if (closed) return;
      closeSource();
      const next = new EventSource(`/api/runs/${encodeURIComponent(runId)}/enrichment/events`);
      source = next;
      eventNames.forEach((eventName) => next.addEventListener(eventName, handleEvent));
      next.onopen = () => {
        if (!closed && source === next) {
          retryCount = 0;
          pollCount = 0;
          onConnectionChange?.(true);
        }
      };
      next.onerror = () => {
        if (closed || source !== next) return;
        closeSource();
        onConnectionChange?.(false);
        void checkRunSnapshot().then((done) => {
          if (done || closed) return;
          if (retryCount < maxRetries) {
            const delayMs = Math.min(15_000, 1_000 * 2 ** retryCount);
            retryCount += 1;
            retryTimer = setTimeout(connect, delayMs);
          } else {
            schedulePoll();
          }
        });
      };
    };

    connect();
    return stop;
  },
  retryEnrichment: (runId, persona) =>
    json<{ run_id: string; background_enrichment?: BackgroundEnrichmentState }>(
      `/api/runs/${encodeURIComponent(runId)}/enrichment/retry`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ persona }),
      },
    ),
  undoRun: async (runId) => {
    const raw = await json<{
      run_id: string;
      session_id: string;
      itinerary: unknown;
      diff?: unknown;
    }>(`/api/runs/${encodeURIComponent(runId)}/undo`, {
      method: "POST",
    });
    return {
      run_id: raw.run_id,
      session_id: raw.session_id,
      itinerary: normalizeAgentItinerary(raw.itinerary),
      diff: normalizeDiff(raw.diff) ?? null,
    };
  },
  replanFromNow: async (runId, payload) => {
    const raw = await json<{
      run_id: string;
      session_id: string | null;
      itinerary: unknown;
      diff?: unknown;
      summary: string;
      kept_past?: string[];
      kept_upcoming?: string[];
      dropped?: string[];
      compressed?: string[];
      now_clock?: string;
    }>(`/api/runs/${encodeURIComponent(runId)}/replan-from-now`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return {
      run_id: raw.run_id,
      session_id: raw.session_id,
      itinerary: normalizeAgentItinerary(raw.itinerary),
      diff: normalizeDiff(raw.diff) ?? null,
      summary: raw.summary,
      kept_past: raw.kept_past ?? [],
      kept_upcoming: raw.kept_upcoming ?? [],
      dropped: raw.dropped ?? [],
      compressed: raw.compressed ?? [],
      now_clock: raw.now_clock ?? "",
    };
  },
  listMemories: async () => {
    const response = await json<{ memories?: UserMemory[] }>("/api/memories");
    return Array.isArray(response.memories) ? response.memories : [];
  },
  createMemory: (content, category = "preference") =>
    json<UserMemory>("/api/memories", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, category }),
    }),
  deleteMemory: async (memoryId) => {
    await json(`/api/memories/${encodeURIComponent(memoryId)}`, {
      method: "DELETE",
    });
  },
  getUsageSummary: (limit) =>
    json<UsageSummaryResponse>(
      `/api/usage/summary${typeof limit === "number" ? `?limit=${encodeURIComponent(String(limit))}` : ""}`,
    ),
  getFxRates: (refresh = false) =>
    json<FxRatesResponse>(`/api/fx/rates${refresh ? "?refresh=1" : ""}`),
  resolveCardProximity: async (runId, items) => {
    const raw = await json<{ proximities?: Record<string, Record<string, unknown>> }>(
      `/api/runs/${encodeURIComponent(runId)}/card-proximity`,
      {
        method: "POST",
        body: JSON.stringify({ items }),
      },
    );
    const out: Record<string, RouteProximityBadge> = {};
    if (raw.proximities && typeof raw.proximities === "object") {
      for (const [id, entry] of Object.entries(raw.proximities)) {
        const prox = normalizeProximity(entry);
        if (prox) out[id] = prox;
      }
    }
    return { proximities: out };
  },
  parsePaste: (payload) =>
    json<ParsedPasteResponse>("/api/parse-paste", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  mediateGroup: async (payload) => {
    const raw = await json<{
      ok: boolean;
      mediation?: Record<string, unknown> | null;
      message?: string;
    }>("/api/mediate-group", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    return {
      ok: Boolean(raw.ok),
      mediation: raw.mediation ? normalizeMediation(raw.mediation) : null,
      message: typeof raw.message === "string" ? raw.message : undefined,
    };
  },
  searchNearby: (payload) =>
    json<NearbySearchResponse>("/api/maps/nearby", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

const EVENT_LABELS: Record<string, string> = {
  answer_delta: "正在生成回答",
  run_start: "开始运行",
  plan_created: "生成任务计划",
  plan_step_update: "更新计划步骤",
  context_assembled: "组装上下文",
  tools_trimmed: "裁剪工具集",
  llm_request: "请求模型",
  llm_attempt: "本地模型达到等待上限",
  llm_response: "模型响应",
  model_fallback: "本地模型故障，切换云端模型",
  tool_call: "调用工具",
  tool_result: "工具返回",
  coverage_check: "覆盖度自检",
  guard_trigger: "触发运行保护",
  replan: "重新规划",
  dependency_warning: "依赖提示",
  memory_loaded: "加载会话记忆",
  memory_hit: "命中用户记忆",
  memory_persisted: "保存会话消息",
  memory_write_scheduled: "安排记忆巩固",
  memory_write: "完成记忆巩固",
  output_validated: "输出校验",
  run_progress: "执行进度",
  run_heartbeat: "仍在运行",
  run_end: "运行结束",
  map_preview: "更新地图地点",
  thinking_delta: "本地模型正在推理",
  llm_reasoning: "本地模型 · 推理",
  agent_progress: "Agent · 进度",
  steer_received: "收到新要求",
  itinerary_diff: "校验器 · 改动摘要",
};

const str = (value: unknown): string | undefined => (typeof value === "string" && value ? value : undefined);
const strList = (value: unknown): string[] | undefined =>
  Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : undefined;

const normalizeGeoPoint = (value: unknown): GeoPoint | undefined => {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const raw = value as Record<string, unknown>;
  const lat = typeof raw.latitude === "number" ? raw.latitude : typeof raw.lat === "number" ? raw.lat : undefined;
  const lng = typeof raw.longitude === "number" ? raw.longitude : typeof raw.lng === "number" ? raw.lng : undefined;
  if (lat === undefined || lng === undefined || !Number.isFinite(lat) || !Number.isFinite(lng)) return undefined;
  return { latitude: lat, longitude: lng };
};

const normalizeProximity = (value: unknown): RouteProximityBadge | undefined => {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const raw = value as Record<string, unknown>;
  const dayIndex = typeof raw.day_index === "number" ? raw.day_index : typeof raw.dayIndex === "number" ? raw.dayIndex : undefined;
  const distanceM = typeof raw.distance_m === "number" ? raw.distance_m : typeof raw.distanceM === "number" ? raw.distanceM : undefined;
  const anchorName = str(raw.anchor_name) ?? str(raw.anchorName);
  const label = str(raw.label);
  const rawTier = str(raw.tier);
  const tier: RouteProximityBadge["tier"] = rawTier === "on_route" || rawTier === "nearby" || rawTier === "detour" ? rawTier : "nearby";
  if (dayIndex === undefined || distanceM === undefined || !anchorName || !label) return undefined;
  return { dayIndex, anchorName, distanceM, tier, label };
};

const normalizeMediation = (value: unknown): GroupMediationPlan | undefined => {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const raw = value as Record<string, unknown>;
  const headline = str(raw.headline);
  const planningPrompt = str(raw.planning_prompt) ?? str(raw.planningPrompt);
  if (!headline || !planningPrompt) return undefined;
  const members = Array.isArray(raw.members)
    ? raw.members.flatMap((m) => {
        if (!m || typeof m !== "object") return [];
        const mr = m as Record<string, unknown>;
        const role = str(mr.role);
        const summary = str(mr.summary);
        if (!role || !summary) return [];
        const hc = strList(mr.hard_constraints) ?? strList(mr.hardConstraints) ?? [];
        return [{ role, summary, hardConstraints: hc }];
      })
    : [];
  const sharedBlocks = Array.isArray(raw.shared_blocks) || Array.isArray(raw.sharedBlocks)
    ? ((raw.shared_blocks ?? raw.sharedBlocks) as unknown[]).flatMap((b) => {
        if (!b || typeof b !== "object") return [];
        const br = b as Record<string, unknown>;
        const slot = str(br.slot) ?? "";
        const title = str(br.title) ?? "";
        const detail = str(br.detail) ?? "";
        return title ? [{ slot, title, detail }] : [];
      })
    : [];
  const splitBlocks = Array.isArray(raw.split_blocks) || Array.isArray(raw.splitBlocks)
    ? ((raw.split_blocks ?? raw.splitBlocks) as unknown[]).flatMap((b) => {
        if (!b || typeof b !== "object") return [];
        const br = b as Record<string, unknown>;
        const slot = str(br.slot) ?? "";
        const title = str(br.title) ?? "";
        const rejoinNote = str(br.rejoin_note) ?? str(br.rejoinNote) ?? "";
        const groups = Array.isArray(br.groups)
          ? br.groups.flatMap((g) => {
              if (!g || typeof g !== "object") return [];
              const gr = g as Record<string, unknown>;
              const m = str(gr.members) ?? "";
              const p = str(gr.plan) ?? "";
              return m && p ? [{ members: m, plan: p }] : [];
            })
          : [];
        return title && groups.length ? [{ slot, title, groups, rejoinNote }] : [];
      })
    : [];
  return {
    headline,
    members,
    conflicts: strList(raw.conflicts) ?? [],
    sharedBlocks,
    splitBlocks,
    planningPrompt,
  };
};

const normalizeToolCard = (value: unknown): ToolCard | undefined => {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const raw = value as Record<string, unknown>;
  const headline = str(raw.headline);
  if (!headline) return undefined;
  const items: ToolCardItem[] = Array.isArray(raw.items)
    ? raw.items.flatMap((entry, index) => {
        if (!entry || typeof entry !== "object") return [];
        const item = entry as Record<string, unknown>;
        const title = str(item.title);
        if (!title) return [];
        const geo = normalizeGeoPoint(item.geo);
        const proximity = normalizeProximity(item.proximity);
        return [{
          id: str(item.id) ?? `item-${index}`,
          title,
          subtitle: str(item.subtitle),
          detail: str(item.detail),
          meta: str(item.meta),
          price: str(item.price),
          url: safeHttpUrl(item.url),
          trainCode: str(item.train_code),
          fromStation: str(item.from_station),
          toStation: str(item.to_station),
          departTime: str(item.depart_time),
          arriveTime: str(item.arrive_time),
          date: str(item.date),
          seat: str(item.seat),
          fareCny: typeof item.fare_cny === "number" ? item.fare_cny : undefined,
          ...(geo ? { geo } : {}),
          ...(proximity ? { proximity } : {}),
        }];
      })
    : [];
  const cardType = str(raw.card_type) as ToolCard["cardType"] | undefined;
  const mediation = normalizeMediation(raw.mediation);
  return {
    cardType: cardType ?? "generic",
    persona: str(raw.persona) ?? "资料服务",
    headline,
    totalCount: typeof raw.total_count === "number" ? raw.total_count : undefined,
    replyable: raw.replyable === true,
    items,
    ...(mediation ? { mediation } : {}),
  };
};

export const normalizeReplyTo = (value: unknown) => {
  if (!value || typeof value !== "object") return undefined;
  const raw = value as Record<string, unknown>;
  const summary = str(raw.summary);
  if (!summary) return undefined;
  return {
    summary,
    callId: str(raw.call_id),
    tool: str(raw.tool),
    persona: str(raw.persona),
    itemLabel: str(raw.item_label),
    cardType: str(raw.card_type),
  };
};

const normalizeDiff = (value: unknown): ItineraryDiff | undefined => {
  if (!value || typeof value !== "object") return undefined;
  const raw = value as Record<string, unknown>;
  const headline = str(raw.headline);
  if (!headline) return undefined;
  return {
    headline,
    items: Array.isArray(raw.items)
      ? raw.items.flatMap((entry) => {
          if (!entry || typeof entry !== "object") return [];
          const item = entry as Record<string, unknown>;
          const detail = str(item.detail);
          if (!detail) return [];
          return [{ section: str(item.section) ?? "itinerary", label: str(item.label) ?? "", before: str(item.before), after: str(item.after), detail }];
        })
      : [],
    budgetBefore: typeof raw.budget_before === "number" ? raw.budget_before : null,
    budgetAfter: typeof raw.budget_after === "number" ? raw.budget_after : null,
    changedSections: strList(raw.changed_sections) ?? [],
  };
};

const normalizeTrains = (value: unknown): AdoptedTrain[] | undefined => {
  if (!Array.isArray(value)) return undefined;
  return value.flatMap((entry) => {
    if (!entry || typeof entry !== "object") return [];
    const raw = entry as Record<string, unknown>;
    return [{
      trainCode: str(raw.train_code) ?? "",
      fromName: str(raw.from_name) ?? "",
      toName: str(raw.to_name) ?? "",
      departureWindow: str(raw.departure_window),
      fareCny: typeof raw.fare_cny === "number" ? raw.fare_cny : undefined,
      evidenceId: str(raw.evidence_id),
    }];
  });
};

const VALID_GUIDE_CATEGORIES = new Set<GuideHighlight["category"]>(["booking", "tip", "food", "spot"]);

const normalizeGuideHighlights = (value: unknown): GuideHighlight[] | undefined => {
  if (!Array.isArray(value)) return undefined;
  const rows: GuideHighlight[] = [];
  for (const entry of value) {
    if (!entry || typeof entry !== "object") continue;
    const raw = entry as Record<string, unknown>;
    const id = str(raw.id);
    const title = str(raw.title);
    if (!id || !title) continue;
    const rawCat = str(raw.category) as GuideHighlight["category"] | undefined;
    const category: GuideHighlight["category"] = rawCat && VALID_GUIDE_CATEGORIES.has(rawCat) ? rawCat : "spot";
    rows.push({
      id,
      callId: str(raw.call_id),
      persona: str(raw.persona) ?? "点点",
      category,
      title,
      summary: str(raw.summary) ?? title,
      adoptable: raw.adoptable === true,
      adoptLabel: str(raw.adopt_label),
    });
  }
  return rows.length ? rows : undefined;
};

export const projectEvent = (raw: Record<string, unknown>): TraceEvent => {
  const kind = typeof raw.event === "string" ? raw.event : "run_start";
  const status = raw.status === "error" || raw.status === "failed" || raw.status === "timeout" || raw.error_code
    ? "error"
    : raw.status === "warning" || raw.status === "cancelled" || raw.status === "budget" || raw.status === "budget_exceeded" || raw.status === "max_steps" || raw.status === "loop_detected" || raw.status === "replan_limit"
      ? "warning"
      : raw.status === "running"
        ? "running"
        : "success";
  const timestamp = typeof raw.ts === "string" ? new Date(raw.ts).toLocaleTimeString("zh-CN", { hour12: false }) : new Date().toLocaleTimeString("zh-CN", { hour12: false });
  const latency = raw.latency_ms ?? raw.duration_ms ?? raw.elapsed_ms;
  const detail = [raw.error_code, raw.error, raw.detail, raw.message].find((value) => typeof value === "string") as string | undefined;
  const tool = [raw.tool, raw.tool_name, raw.name].find((value) => typeof value === "string") as string | undefined;
  const sseId = str(raw.id ?? raw.event_id);
  return {
    id: `${kind}-${String(raw.ts ?? Date.now())}-${Math.random().toString(16).slice(2)}`,
    ...(sseId ? { sseId } : {}),
    kind: kind as TraceEvent["kind"],
    label: typeof raw.label === "string" ? raw.label : EVENT_LABELS[kind] ?? kind.replace(/_/g, " "),
    status,
    timestamp,
    latencyMs: typeof latency === "number" ? latency : undefined,
    detail,
    code: str(raw.code ?? raw.error_code),
    tool,
    model: typeof raw.model === "string" ? raw.model : undefined,
    step: typeof raw.step === "number" ? raw.step : undefined,
    phase: typeof raw.phase === "string" ? raw.phase : undefined,
    activeTool: typeof raw.active_tool === "string" ? raw.active_tool : undefined,
    text: (kind === "answer_delta" || kind === "thinking_delta" || kind === "llm_reasoning") && typeof raw.text === "string" ? raw.text : undefined,
    runId: str(raw.run_id),
    callId: str(raw.call_id),
    targetPersona: str(raw.target_persona),
    callSummary: str(raw.call_summary),
    toolCard: kind === "tool_result" ? normalizeToolCard(raw.tool_card) : undefined,
    guideHighlights: kind === "tool_result" ? normalizeGuideHighlights(raw.guide_highlights) : undefined,
    adoptedCallIds: strList(raw.adopted_call_ids),
    validatedCallIds: strList(raw.validated_call_ids),
    adoptedTrains: normalizeTrains(raw.adopted_trains),
    thinkingSource: raw.source === "model" || raw.source === "plan" ? raw.source : undefined,
    mode: str(raw.mode),
    replyTo: normalizeReplyTo(raw.reply_to),
    pendingSections: strList(raw.pending_sections),
    diff: kind === "itinerary_diff" ? normalizeDiff(raw.diff) : undefined,
    osmAttribution: kind === "tool_result" && raw.ok === true && raw.osm_attribution === true,
    assessment: kind === "output_validated" && ["passed", "pending"].includes(String(raw.evidence_status)) &&
      ["complete", "attention", "needs_revision", "not_assessed"].includes(String(raw.experience_status))
      ? { evidence: raw.evidence_status as "passed" | "pending",
          experience: raw.experience_status as NonNullable<TraceEvent["assessment"]>["experience"],
          issues: Array.isArray(raw.experience_issues) ? raw.experience_issues.filter((v): v is string => typeof v === "string") : [] }
      : undefined,
    stopReason: kind === "run_end" && typeof raw.stop_reason === "string" ? raw.stop_reason : undefined,
    nextStep: kind === "run_end" && typeof raw.next_step === "string" ? raw.next_step : undefined,
    context: kind === "context_assembled" && typeof raw.total_tokens === "number" &&
      typeof raw.budget === "number" && raw.budget > 0
      ? { tokens: raw.total_tokens, budget: raw.budget }
      : undefined,
    mapPreview: kind === "map_preview" ? normalizeAgentItinerary(raw.map_preview) ?? undefined : undefined,
    usage: (kind === "llm_response" || kind === "plan_created" || kind === "replan") && raw.usage && typeof raw.usage === "object"
      ? (() => {
          const usage = raw.usage as Record<string, unknown>;
          const promptTokens = typeof usage.prompt_tokens === "number" ? usage.prompt_tokens : 0;
          const completionTokens = typeof usage.completion_tokens === "number" ? usage.completion_tokens : 0;
          return {
            promptTokens,
            completionTokens,
            totalTokens: typeof usage.total_tokens === "number" ? usage.total_tokens : promptTokens + completionTokens,
            cachedTokens: typeof usage.cached_tokens === "number" ? usage.cached_tokens : undefined,
          };
        })()
      : undefined,
  };
};
