export type RunStatus = "idle" | "submitted" | "running" | "failed" | "timeout" | "budget" | "stopped" | "cancelled";

export type SourceKind = "tool" | "memory" | "knowledge" | "inference";

export interface SourceRef {
  kind: SourceKind;
  label: string;
  confidence?: number;
  detail?: string;
}

export interface InspirationRef {
  identity: string;
  title: string;
  url: string;
  label: "攻略灵感，仅供参考";
}

export interface GeoPoint {
  latitude: number;
  longitude: number;
}

export interface MapPlace {
  id: string;
  name: string;
  geo: GeoPoint;
  coordinateSystem: "GCJ-02" | "WGS84";
  dayIndexes: number[];
}

export interface TravelItem {
  title: string;
  kind?: string;
  fixedTime?: boolean;
  start?: string;
  end?: string;
  location?: string;
  geo?: GeoPoint;
  description: string;
  cost?: number;
  source: SourceRef;
  sourceCallId?: string;
  sourceTool?: string;
  navigationUrl?: string;
}

export interface UserMemory {
  memory_id: string;
  content: string;
  category: string;
  source: string;
  confidence: number;
  updated_at: string;
  expires_at?: string | null;
}

export interface TravelDay {
  date: string;
  label: string;
  weather: string;
  weatherPending?: boolean;
  weatherRetrievedAt?: string;
  weatherPlaceId?: string;
  temperature: string;
  items: TravelItem[];
  source: SourceRef;
}

export interface TransportOption {
  from: string;
  to: string;
  mode: string;
  routeName?: string;
  duration?: string;
  cost?: number;
  instruction: string;
  source: SourceRef;
}

export interface TransportLeg {
  status?: "pending" | "verified" | "self_arranged";
  availableWindow?: string;
  arrivalDeadline?: string;
  recommendedMode?: string;
  from: string;
  to: string;
  mode: string;
  duration: string;
  detail: string;
  routeGeometry?: GeoPoint[];
  coordinateSystem?: "GCJ-02" | "WGS84";
  dayIndex?: number;
  cost?: number;
  knownCost?: number;
  costStatus?: "complete" | "partial" | "unknown";
  fareSources?: SourceRef[];
  alternatives?: TransportOption[];
  source: SourceRef;
  sourceCallId?: string;
  sourceTool?: string;
  navigationUrl?: string;
}

export interface BudgetItem {
  id?: string;
  label: string;
  value: number | null;
  provenanceStatus?: "verified" | "planning_estimate" | "user_provided" | "unknown";
  calculation?: string;
  basis?: string;
  appliesTo?: string;
  unitPrice?: number;
  quantity?: number;
  unit?: string;
  provenanceMessage?: string;
  sources?: { tool?: string; label: string; fetchedAt?: string; url?: string; evidenceId?: string }[];
}

export interface Itinerary {
  title: string;
  destination: string;
  dateRange: string;
  travelers: number | null;
  budget: number | null;
  estimatedCost: number | null;
  budgetBreakdown: BudgetItem[];
  summary: string;
  transport: TransportLeg[];
  manualTransfers?: { id: string; date: string; from: string; to: string; recommendedMode: string; arrivalDeadline?: string; message: string }[];
  days: TravelDay[];
  inspirationRefs?: InspirationRef[];
  unconfirmed: string[];
  advisories?: string[];
  sources: SourceRef[];
  mapPlaces?: MapPlace[];
  mapPending?: string[];
  placeCoverage?: { name: string; parentName?: string; status: "verified" | "pending"; placeId?: string; dayIndexes: number[]; required: boolean }[];
  transportCoverage?: { id: string; dayIndex: number; date?: string; kind?: "local" | "arrival" | "departure" | "intercity"; mode?: string; from: string; to: string; status: "pending" | "verified" | "failed" | "deferred" | "not_required" | "self_arranged"; reason?: string; availableWindow?: string; arrivalDeadline?: string }[];
  hotelSearch?: { status: string; area: string; fetchedAt: string; selectedId: string; checkIn: string; checkOut: string; rooms: number | null; nights: number | null; adultsPerRoom: number | null; notes: string[]; offers: { id: string; name: string; address: string; roomName: string; distance: number | null; perNight: number | null; total: number | null; breakfast: string; cancellation: string }[] };
  attractionRules?: { name: string; status: string; note: string; sourceUrl: string; checkedAt: string }[];
}

export type EventKind =
  | "model_fallback"
  | "answer_delta"
  | "thinking_delta"
  | "llm_reasoning"
  | "agent_progress"
  | "steer_received"
  | "itinerary_diff"
  | "run_start"
  | "plan_created"
  | "plan_step_update"
  | "context_assembled"
  | "tools_trimmed"
  | "llm_request"
  | "llm_attempt"
  | "llm_response"
  | "tool_call"
  | "tool_result"
  | "coverage_check"
  | "guard_trigger"
  | "replan"
  | "dependency_warning"
  | "memory_loaded"
  | "memory_hit"
  | "memory_persisted"
  | "memory_write_scheduled"
  | "memory_write"
  | "output_validated"
  | "run_progress"
  | "run_heartbeat"
  | "map_preview"
  | "run_end";

export interface ReplyReference {
  callId?: string;
  tool?: string;
  persona?: string;
  summary: string;
  itemLabel?: string;
  cardType?: string;
}

export interface RouteProximityBadge {
  dayIndex: number;
  anchorName: string;
  distanceM: number;
  tier: "on_route" | "nearby" | "detour";
  label: string;
}

export interface GroupMediationMember {
  role: string;
  summary: string;
  hardConstraints: string[];
}

export interface GroupMediationSharedBlock {
  slot: string;
  title: string;
  detail: string;
}

export interface GroupMediationSplitBlock {
  slot: string;
  title: string;
  groups: { members: string; plan: string }[];
  rejoinNote: string;
}

export interface GroupMediationPlan {
  headline: string;
  members: GroupMediationMember[];
  conflicts: string[];
  sharedBlocks: GroupMediationSharedBlock[];
  splitBlocks: GroupMediationSplitBlock[];
  planningPrompt: string;
}

export interface ParsedRednotePlace {
  id: string;
  name: string;
  category: "spot" | "food";
  note?: string;
  proximity?: RouteProximityBadge;
}

export interface ParsedPasteResponse {
  ok: boolean;
  mode: "booking_text" | "booking_image" | "rednote_share";
  needs_manual_text?: boolean;
  booking?: Record<string, unknown> | null;
  lock_text?: string;
  share_url?: string;
  note_title?: string;
  places?: ParsedRednotePlace[];
  message?: string;
}

export interface ToolCardItem {
  id: string;
  title: string;
  subtitle?: string;
  detail?: string;
  meta?: string;
  price?: string;
  url?: string;
  trainCode?: string;
  fromStation?: string;
  toStation?: string;
  departTime?: string;
  arriveTime?: string;
  date?: string;
  seat?: string;
  fareCny?: number;
  geo?: GeoPoint;
  proximity?: RouteProximityBadge;
}

export interface ToolCard {
  cardType: "rail" | "route" | "place" | "guide" | "flight" | "hotel" | "rednote" | "weather" | "diandian" | "validation" | "mediation" | "generic";
  persona: string;
  headline: string;
  totalCount?: number;
  replyable?: boolean;
  items?: ToolCardItem[];
  mediation?: GroupMediationPlan;
}

export interface AdoptedTrain {
  trainCode: string;
  fromName: string;
  toName: string;
  departureWindow?: string;
  fareCny?: number;
  evidenceId?: string;
}

export interface ItineraryDiffItem {
  section: string;
  label: string;
  before?: string;
  after?: string;
  detail: string;
}

export interface ItineraryDiff {
  headline: string;
  items: ItineraryDiffItem[];
  budgetBefore?: number | null;
  budgetAfter?: number | null;
  changedSections: string[];
}

export interface GuideHighlight {
  id: string;
  callId?: string;
  persona: string;
  category: "booking" | "tip" | "food" | "spot";
  title: string;
  summary: string;
  adoptable?: boolean;
  adoptLabel?: string;
}

export interface TraceEvent {
  id: string;
  sseId?: string;
  kind: EventKind;
  label: string;
  status: "pending" | "running" | "success" | "warning" | "error";
  timestamp: string;
  runId?: string;
  callId?: string;
  latencyMs?: number;
  detail?: string;
  code?: string;
  tool?: string;
  targetPersona?: string;
  callSummary?: string;
  toolCard?: ToolCard;
  guideHighlights?: GuideHighlight[];
  adoptedCallIds?: string[];
  validatedCallIds?: string[];
  adoptedTrains?: AdoptedTrain[];
  thinkingSource?: "model" | "plan";
  mode?: string;
  replyTo?: ReplyReference;
  pendingSections?: string[];
  diff?: ItineraryDiff;
  model?: string;
  step?: number;
  phase?: string;
  activeTool?: string;
  text?: string;
  osmAttribution?: boolean;
  assessment?: {
    evidence: "passed" | "pending";
    experience: "complete" | "attention" | "needs_revision" | "not_assessed";
    issues: string[];
  };
  /** run_end 带上"为什么停 + 下一步补什么"，缺了用户只能看到"运行结束"。 */
  stopReason?: string;
  nextStep?: string;
  usage?: { promptTokens: number; completionTokens: number; totalTokens: number; cachedTokens?: number };
  context?: { tokens: number; budget: number };
  mapPreview?: Itinerary;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  runId?: string;
  replyTo?: ReplyReference;
}

export interface SessionSummary {
  id: string;
  title: string;
  preview: string;
  updatedAt: string;
  status: RunStatus;
}

export interface ChatLocateTarget {
  callId?: string;
  persona?: string;
  nonce: number;
}

export interface BackgroundEnrichmentState {
  run_id?: string;
  status: "running" | "done" | "cancelled" | "idle";
  personas?: string[];
  active_persona?: string | null;
  active_tool?: string | null;
  label?: string;
  started_at?: string | null;
  ended_at?: string | null;
  elapsed_ms?: number;
  succeeded?: string[];
  failed?: string[];
}

export interface ReplayPayload {
  session: SessionSummary;
  messages: ChatMessage[];
  itinerary: Itinerary | null;
  itineraryStatus?: RunStatus | null;
  itineraryRunId?: string | null;
  isCachedItinerary?: boolean;
  events: TraceEvent[];
}
