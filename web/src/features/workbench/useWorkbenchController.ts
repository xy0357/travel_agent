import { useWorkbenchState } from "./useWorkbenchState";
import { useWorkbenchEffects } from "./useWorkbenchEffects";
import { useWishlist } from "./useWishlist";
import { createHistoryActions } from "./historyActions";
import { createRunActions } from "./runActions";
import { createViewActions } from "./viewActions";
import { formatSessionTime, isInternalPlannerMessage } from "./sessionState";
import type { WorkbenchActions } from "./contracts";

export function useWorkbenchController() {
  const state = useWorkbenchState();
  // Factories only define callbacks; cross-group actions resolve when invoked.
  const getActions = (): WorkbenchActions => actions;
  const actions: WorkbenchActions = {
    ...createHistoryActions(state, getActions),
    ...createRunActions(state, getActions),
    ...createViewActions(state, getActions),
  };
  state.latestActionsRef.current = actions;
  useWorkbenchEffects(state, actions);
  const wishlistState = useWishlist({
    runId: state.payload.itineraryRunId ?? state.viewedRunId ?? state.activeRunId,
    sessionId: state.payload.session.id,
    isLive: state.isLive && !state.itineraryReadOnly,
  });
  return { ...state, ...actions, ...wishlistState, formatSessionTime, isInternalPlannerMessage };
}
export type WorkbenchController = ReturnType<typeof useWorkbenchController>;
