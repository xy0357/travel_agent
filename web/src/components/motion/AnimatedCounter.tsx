import { useEffect, useRef, useState } from "react";
import { prefersReducedMotion } from "../../lib/motionPrimitives";

export function AnimatedCounter({
  value,
  durationMs = 420,
  formatter = (n: number) => String(Math.round(n)),
  className = "",
}: {
  value: number;
  durationMs?: number;
  formatter?: (n: number) => string;
  className?: string;
}) {
  const [display, setDisplay] = useState(value);
  const fromRef = useRef(value);

  useEffect(() => {
    const startVal = fromRef.current;
    if (startVal === value || prefersReducedMotion() || typeof window === "undefined") {
      fromRef.current = value;
      setDisplay(value);
      return;
    }

    const startTime = performance.now();
    let frame = 0;

    const tick = (now: number) => {
      const elapsed = now - startTime;
      const t = Math.min(1, elapsed / Math.max(1, durationMs));
      const eased = 1 - (1 - t) ** 3;
      const cur = startVal + (value - startVal) * eased;
      setDisplay(cur);
      if (t < 1) {
        frame = window.requestAnimationFrame(tick);
      } else {
        fromRef.current = value;
      }
    };

    frame = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frame);
  }, [value, durationMs]);

  return <span className={`animated-counter ${className}`.trim()}>{formatter(display)}</span>;
}
