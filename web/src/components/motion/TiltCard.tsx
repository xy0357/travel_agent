import { useRef, useState } from "react";
import type { MouseEvent, ReactNode } from "react";
import { computeTiltAngles, prefersReducedMotion } from "../../lib/motionPrimitives";

export function TiltCard({
  children,
  className = "",
  maxDeg = 4,
}: {
  children: ReactNode;
  className?: string;
  maxDeg?: number;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [tilt, setTilt] = useState({ rotateX: 0, rotateY: 0, glowX: 50, glowY: 50 });

  const handleMove = (event: MouseEvent<HTMLDivElement>) => {
    if (prefersReducedMotion() || !wrapRef.current) return;
    const rect = wrapRef.current.getBoundingClientRect();
    const nx = ((event.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const ny = ((event.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1;
    setTilt(computeTiltAngles(nx, ny, maxDeg));
  };

  const reset = () => setTilt({ rotateX: 0, rotateY: 0, glowX: 50, glowY: 50 });

  return (
    <div
      ref={wrapRef}
      className={`tilt-card-wrap ${className}`.trim()}
      onMouseMove={handleMove}
      onMouseLeave={reset}
    >
      <div
        className="tilt-card-inner"
        style={{
          transform:
            tilt.rotateX === 0 && tilt.rotateY === 0
              ? undefined
              : `rotateX(${tilt.rotateX}deg) rotateY(${tilt.rotateY}deg)`,
        }}
      >
        {children}
        <span
          className="tilt-card-glint"
          aria-hidden="true"
          style={
            {
              "--glow-x": `${tilt.glowX}%`,
              "--glow-y": `${tilt.glowY}%`,
            } as React.CSSProperties
          }
        />
      </div>
    </div>
  );
}
