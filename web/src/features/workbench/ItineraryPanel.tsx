import { useEffect, useRef } from "react";
import { api } from "../../lib/api";
import { createItineraryPatchCoordinator } from "../../lib/itineraryPatchQueue";
import { pushToast } from "../../lib/motionPrimitives";
import { normalizeAgentItinerary } from "../../lib/normalize";
import { Inspector, InspectorFrame } from "../../components/TripDetails";
import type { WorkbenchController } from "./useWorkbenchController";

export function ItineraryPanel({
  workbench,
  generation,
}: {
  workbench: WorkbenchController;
  generation: number;
}) {
  const {
    payload,
    setPayload,
    inspectorTab,
    setInspectorTab,
    setInspectorOpen,
    runGeneration,
    isSending,
    pendingSections,
    quickEditItinerary,
    replanDayFromNow,
    wishlist,
    portableMode,
    setPortableMode,
    focusedMapEntryId,
    isOffline,
    itineraryReadOnly,
    addWishlistItem,
  } = workbench;
  const mapGeneration = generation;
  const targetRunId = itineraryReadOnly ? null : payload.itineraryRunId ?? null;
  const itineraryRef = useRef(payload.itinerary);
  itineraryRef.current = payload.itinerary;
  const contextRef = useRef({ mapGeneration, targetRunId });
  contextRef.current = { mapGeneration, targetRunId };

  const patchCoordinatorRef = useRef<ReturnType<typeof createItineraryPatchCoordinator> | null>(null);
  if (!patchCoordinatorRef.current) {
    patchCoordinatorRef.current = createItineraryPatchCoordinator({
      patchItinerary: (runId, patch) => api.patchItinerary(runId, patch),
      normalizeItinerary: normalizeAgentItinerary,
      getItinerary: () => itineraryRef.current,
      setItinerary: (updater) =>
        setPayload((current) => ({ ...current, itinerary: updater(current.itinerary) })),
      isStaleContext: (runId) =>
        contextRef.current.mapGeneration !== runGeneration.current ||
        contextRef.current.targetRunId !== runId,
      onSuccess: (title) => pushToast({ title, tone: "success" }),
      onError: (title, description) => pushToast({ title, description, tone: "error" }),
    });
  }

  useEffect(() => {
    patchCoordinatorRef.current?.reset();
  }, [mapGeneration, targetRunId]);

  return (
    <InspectorFrame>
      {itineraryReadOnly && (
        <p role="status">{isOffline ? "离线行程仅供查看，联网后可以编辑。" : "这是离线副本，请从历史打开在线行程后编辑。"}</p>
      )}
      <Inspector
        itinerary={payload.itinerary}
        tab={inspectorTab}
        onTabChange={setInspectorTab}
        runId={targetRunId}
        runStatus={payload.itineraryStatus ?? workbench.runStatus}
        sessionId={payload.session.id}
        isUpdating={isSending}
        pendingSections={pendingSections}
        wishlist={wishlist}
        initialPortable={portableMode}
        onPortableChange={setPortableMode}
        initialMapEntryId={focusedMapEntryId}
        isOffline={isOffline}
        onAddToWishlist={itineraryReadOnly ? undefined : (input) => void addWishlistItem(input)}
        onQuickEdit={itineraryReadOnly ? undefined : (prompt) => void quickEditItinerary(prompt)}
        onReplanFromNow={itineraryReadOnly ? undefined : (input) => void replanDayFromNow(input)}
        onInlineUpdate={itineraryReadOnly ? undefined : (updater, patch) => {
          void patchCoordinatorRef.current?.enqueue({
            runId: targetRunId,
            isOffline,
            updater,
            patch,
          });
        }}
        onMapUpdated={(raw, requestRunId) => {
          if (
            mapGeneration !== runGeneration.current ||
            requestRunId !== contextRef.current.targetRunId
          )
            return;
          const itinerary = normalizeAgentItinerary(raw);
          if (itinerary)
            setPayload((current) => {
              const answer =
                raw &&
                typeof raw === "object" &&
                "answer" in raw &&
                typeof raw.answer === "string"
                  ? raw.answer
                  : null;
              const lastAssistant = current.messages.reduce(
                (last, message, index) =>
                  message.role === "assistant" && message.runId === requestRunId
                    ? index
                    : last,
                -1,
              );
              return {
                ...current,
                itinerary,
                messages: answer
                  ? current.messages.map((message, index) =>
                      index === lastAssistant
                        ? { ...message, content: answer }
                        : message,
                    )
                  : current.messages,
              };
            });
        }}
        onClose={() => setInspectorOpen(false)}
      />
    </InspectorFrame>
  );
}
