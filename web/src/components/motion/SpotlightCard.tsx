import { useRef } from "react";
import type { HTMLAttributes, MouseEvent, ReactNode } from "react";
import { prefersReducedMotion } from "../../lib/motionPrimitives";

export interface SpotlightCardProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode;
}

export function SpotlightCard({
  children,
  className = "",
  onMouseMove,
  ...rest
}: SpotlightCardProps) {
  const ref = useRef<HTMLDivElement | null>(null);

  const handleMove = (event: MouseEvent<HTMLDivElement>) => {
    onMouseMove?.(event);
    if (prefersReducedMotion() || !ref.current) return;
    const rect = ref.current.getBoundingClientRect();
    ref.current.style.setProperty("--spot-x", `${event.clientX - rect.left}px`);
    ref.current.style.setProperty("--spot-y", `${event.clientY - rect.top}px`);
  };

  return (
    <div
      ref={ref}
      {...rest}
      className={`spotlight-card ${className}`.trim()}
      onMouseMove={handleMove}
    >
      {children}
    </div>
  );
}
