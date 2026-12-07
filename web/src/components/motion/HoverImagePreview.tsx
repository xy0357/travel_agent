import { useState } from "react";
import type { MouseEvent, ReactNode } from "react";

export function HoverImagePreview({
  src,
  title,
  subtitle,
  children,
}: {
  src: string;
  title: string;
  subtitle?: string;
  children: ReactNode;
}) {
  const [pos, setPos] = useState<{ x: number; y: number } | null>(null);

  const clampPos = (clientX: number, clientY: number) => {
    const w = typeof window !== "undefined" ? window.innerWidth : 1280;
    const h = typeof window !== "undefined" ? window.innerHeight : 800;
    return {
      x: Math.max(12, Math.min(w - 240, clientX + 14)),
      y: Math.max(12, Math.min(h - 190, clientY - 140)),
    };
  };

  return (
    <span
      className="hover-preview-trigger"
      onMouseEnter={(e: MouseEvent<HTMLSpanElement>) => setPos(clampPos(e.clientX, e.clientY))}
      onMouseMove={(e: MouseEvent<HTMLSpanElement>) => setPos(clampPos(e.clientX, e.clientY))}
      onMouseLeave={() => setPos(null)}
    >
      {children}
      {pos && (
        <span
          className="hover-preview-card"
          role="presentation"
          style={{ left: `${pos.x}px`, top: `${pos.y}px` }}
        >
          <img src={src} alt={title} loading="lazy" />
          <span className="hover-preview-caption">
            <span>{title}</span>
            {subtitle && <small>{subtitle}</small>}
          </span>
        </span>
      )}
    </span>
  );
}
