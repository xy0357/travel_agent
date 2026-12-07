import { MoveHorizontal } from "lucide-react";
import { useRef, useState } from "react";
import type { PointerEvent } from "react";

export function ImageCompareSlider({
  beforeSrc,
  afterSrc,
  beforeLabel = "实景 A",
  afterLabel = "实景 B",
  beforeAlt = "",
  afterAlt = "",
}: {
  beforeSrc: string;
  afterSrc: string;
  beforeLabel?: string;
  afterLabel?: string;
  beforeAlt?: string;
  afterAlt?: string;
}) {
  const [ratio, setRatio] = useState(50);
  const dragging = useRef(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const updateFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setRatio(Math.max(4, Math.min(96, Math.round(pct * 10) / 10)));
  };

  return (
    <div
      ref={containerRef}
      className="image-compare"
      role="slider"
      tabIndex={0}
      aria-label="双景实拍对比滑块"
      aria-valuemin={4}
      aria-valuemax={96}
      aria-valuenow={Math.round(ratio)}
      onPointerDown={(e: PointerEvent<HTMLDivElement>) => {
        dragging.current = true;
        e.currentTarget.setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      }}
      onPointerMove={(e: PointerEvent<HTMLDivElement>) => {
        if (!dragging.current) return;
        updateFromClientX(e.clientX);
      }}
      onPointerUp={(e: PointerEvent<HTMLDivElement>) => {
        dragging.current = false;
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      }}
      onPointerCancel={() => {
        dragging.current = false;
      }}
      onKeyDown={(e) => {
        if (e.key === "ArrowLeft") {
          e.preventDefault();
          setRatio((r) => Math.max(4, r - 6));
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          setRatio((r) => Math.min(96, r + 6));
        }
      }}
    >
      <img src={afterSrc} alt={afterAlt || afterLabel} draggable={false} />
      <div
        className="image-compare-before"
        style={{ clipPath: `inset(0 ${100 - ratio}% 0 0)` }}
      >
        <img src={beforeSrc} alt={beforeAlt || beforeLabel} draggable={false} />
      </div>
      <div className="image-compare-divider" style={{ left: `${ratio}%` }} aria-hidden="true">
        <span className="image-compare-knob">
          <MoveHorizontal size={15} />
        </span>
      </div>
      <span className="image-compare-tag is-left">{beforeLabel}</span>
      <span className="image-compare-tag is-right">{afterLabel}</span>
    </div>
  );
}
