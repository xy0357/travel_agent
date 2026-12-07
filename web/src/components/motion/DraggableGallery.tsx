import { ChevronLeft, ChevronRight } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { MouseEvent, ReactNode } from "react";

export function DraggableGallery({
  children,
  ariaLabel = "可拖拽照片画廊",
  className = "",
}: {
  children: ReactNode;
  ariaLabel?: string;
  className?: string;
}) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const dragState = useRef<{ startX: number; scrollLeft: number; moved: boolean } | null>(null);
  const suppressNextClickRef = useRef(false);
  const resetClickTimerRef = useRef<number | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(
    () => () => {
      if (resetClickTimerRef.current !== null) {
        window.clearTimeout(resetClickTimerRef.current);
        resetClickTimerRef.current = null;
      }
    },
    [],
  );

  const scrollByStep = (dir: -1 | 1) => {
    const el = trackRef.current;
    if (!el) return;
    el.scrollBy({ left: dir * 340, behavior: "smooth" });
  };

  return (
    <div className={`draggable-gallery-wrap ${className}`.trim()}>
      <div
        ref={trackRef}
        className={`draggable-gallery-track ${dragging ? "is-dragging" : ""}`.trim()}
        aria-label={ariaLabel}
        onMouseDown={(e: MouseEvent<HTMLDivElement>) => {
          if (e.button !== 0 || !trackRef.current) return;
          suppressNextClickRef.current = false;
          dragState.current = {
            startX: e.pageX,
            scrollLeft: trackRef.current.scrollLeft,
            moved: false,
          };
          setDragging(true);
        }}
        onMouseMove={(e: MouseEvent<HTMLDivElement>) => {
          const st = dragState.current;
          if (!st || !trackRef.current) return;
          const delta = e.pageX - st.startX;
          if (Math.abs(delta) > 5) st.moved = true;
          trackRef.current.scrollLeft = st.scrollLeft - delta;
        }}
        onMouseUp={() => {
          if (dragState.current?.moved) {
            suppressNextClickRef.current = true;
            if (resetClickTimerRef.current !== null) {
              window.clearTimeout(resetClickTimerRef.current);
            }
            resetClickTimerRef.current = window.setTimeout(() => {
              resetClickTimerRef.current = null;
              suppressNextClickRef.current = false;
            }, 0);
          }
          dragState.current = null;
          setDragging(false);
        }}
        onMouseLeave={() => {
          dragState.current = null;
          setDragging(false);
        }}
        onClickCapture={(e) => {
          if (suppressNextClickRef.current || dragState.current?.moved) {
            suppressNextClickRef.current = false;
            e.preventDefault();
            e.stopPropagation();
          }
        }}
      >
        {children}
      </div>
      <div className="draggable-gallery-nav" aria-label="画廊滚动控制">
        <button type="button" onClick={() => scrollByStep(-1)} aria-label="向左滑动">
          <ChevronLeft size={16} />
        </button>
        <button type="button" onClick={() => scrollByStep(1)} aria-label="向右滑动">
          <ChevronRight size={16} />
        </button>
      </div>
    </div>
  );
}
