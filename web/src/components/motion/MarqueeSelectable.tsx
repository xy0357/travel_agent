import { useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent, ReactNode } from "react";
import { normalizeMarqueeRect, rectsIntersect, type RectBox } from "../../lib/motionPrimitives";

export function MarqueeSelectable({
  selectedIds,
  onChangeSelection,
  itemSelector = "[data-marquee-id]",
  className = "",
  children,
}: {
  selectedIds: string[];
  onChangeSelection: (nextIds: string[]) => void;
  itemSelector?: string;
  className?: string;
  children: ReactNode;
}) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [box, setBox] = useState<RectBox | null>(null);
  const originRef = useRef<{
    x: number;
    y: number;
    pointerId: number;
    captured: boolean;
    baseSelected: string[];
    additive: boolean;
  } | null>(null);

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    const target = event.target as HTMLElement;
    if (target.closest("button, a, input, select, textarea, [data-no-marquee]")) {
      return;
    }
    const additive = event.shiftKey || event.ctrlKey || event.metaKey;
    originRef.current = {
      x: event.clientX,
      y: event.clientY,
      pointerId: event.pointerId,
      captured: false,
      baseSelected: additive ? [...selectedIds] : [],
      additive,
    };
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const origin = originRef.current;
    const host = hostRef.current;
    if (!origin || !host) return;
    const rect = normalizeMarqueeRect(origin, { x: event.clientX, y: event.clientY });
    if (rect.width < 6 && rect.height < 6) return;

    if (!origin.captured) {
      origin.captured = true;
      try {
        event.currentTarget.setPointerCapture(origin.pointerId);
      } catch {
        // Ignore if pointer already ended.
      }
    }

    const hostRect = host.getBoundingClientRect();
    setBox({
      left: rect.left - hostRect.left,
      top: rect.top - hostRect.top,
      right: rect.right - hostRect.left,
      bottom: rect.bottom - hostRect.top,
      width: rect.width,
      height: rect.height,
    });

    const hits: string[] = [...origin.baseSelected];
    const items = host.querySelectorAll<HTMLElement>(itemSelector);
    for (const el of items) {
      const id = el.dataset.marqueeId;
      if (!id) continue;
      const r = el.getBoundingClientRect();
      if (
        rectsIntersect(rect, {
          left: r.left,
          top: r.top,
          right: r.right,
          bottom: r.bottom,
          width: r.width,
          height: r.height,
        })
      ) {
        if (!hits.includes(id)) hits.push(id);
      }
    }
    onChangeSelection(hits);
  };

  const handlePointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    const origin = originRef.current;
    if (!origin) return;
    if (origin.captured && event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    originRef.current = null;
    setBox(null);
  };

  return (
    <div
      ref={hostRef}
      className={`marquee-container ${className}`.trim()}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
    >
      {children}
      {box && (
        <div
          className="marquee-box"
          aria-hidden="true"
          style={{
            left: `${box.left}px`,
            top: `${box.top}px`,
            width: `${box.width}px`,
            height: `${box.height}px`,
          }}
        />
      )}
    </div>
  );
}
