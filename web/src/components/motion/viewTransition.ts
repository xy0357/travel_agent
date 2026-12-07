import { prefersReducedMotion } from "../../lib/motionPrimitives";

type DocumentWithTransition = Document & {
  startViewTransition?: (updateCallback: () => void) => { finished: Promise<void> };
};

export function runViewTransition(update: () => void): void {
  if (
    typeof document === "undefined" ||
    prefersReducedMotion() ||
    typeof (document as DocumentWithTransition).startViewTransition !== "function"
  ) {
    update();
    return;
  }
  try {
    (document as DocumentWithTransition).startViewTransition!(update);
  } catch {
    update();
  }
}
