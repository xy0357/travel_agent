import { useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";

const STORAGE_KEY = "travel-agent-dock-width";
const DEFAULT_WIDTH = 392;
const MIN_WIDTH = 320;
const MAX_WIDTH = 600;

function readInitialWidth(): number {
  if (typeof window === "undefined") return DEFAULT_WIDTH;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? Number(raw) : DEFAULT_WIDTH;
    if (Number.isFinite(parsed)) {
      return Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, Math.round(parsed)));
    }
  } catch {
    // Ignore storage access failures.
  }
  return DEFAULT_WIDTH;
}

export function ResizableSplit() {
  const [width, setWidth] = useState<number>(readInitialWidth);
  const [dragging, setDragging] = useState(false);
  const widthRef = useRef(width);
  widthRef.current = width;
  const handleRef = useRef<HTMLDivElement | null>(null);
  const startRef = useRef<{ x: number; startWidth: number } | null>(null);

  useEffect(() => {
    const splitEl = handleRef.current?.closest<HTMLElement>(".conversation-split");
    if (splitEl) {
      splitEl.style.setProperty("--dock-width", `${width}px`);
    }
  }, [width]);

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    setDragging(true);
    startRef.current = { x: event.clientX, startWidth: width };
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragging || !startRef.current) return;
    const delta = startRef.current.x - event.clientX;
    const next = Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, Math.round(startRef.current.startWidth + delta)));
    widthRef.current = next;
    setWidth(next);
  };

  const onPointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    setDragging(false);
    startRef.current = null;
    try {
      window.localStorage.setItem(STORAGE_KEY, String(widthRef.current));
    } catch {
      // Ignore storage failure.
    }
  };

  const resetWidth = () => {
    setWidth(DEFAULT_WIDTH);
    try {
      window.localStorage.setItem(STORAGE_KEY, String(DEFAULT_WIDTH));
    } catch {
      // Ignore storage failure.
    }
  };

  return (
    <div
      ref={handleRef}
      role="separator"
      aria-orientation="vertical"
      aria-label="左右分栏宽度调节"
      aria-valuemin={MIN_WIDTH}
      aria-valuemax={MAX_WIDTH}
      aria-valuenow={width}
      title="左右拖拽调整侧栏宽度 · 双击恢复默认"
      className={`resizable-split-handle ${dragging ? "is-dragging" : ""}`.trim()}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
      onDoubleClick={resetWidth}
    />
  );
}
