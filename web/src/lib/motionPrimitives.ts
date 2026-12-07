interface Offset2D {
  x: number;
  y: number;
}

interface TiltResult {
  rotateX: number;
  rotateY: number;
  glowX: number;
  glowY: number;
}

export interface RectBox {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}

export type PopoverPlacement = "top" | "bottom" | "left" | "right";

export interface CommandPaletteItem {
  id: string;
  label: string;
  group: string;
  keywords?: string;
  shortcut?: string;
}

export interface ToastItem {
  id: string;
  title: string;
  description?: string;
  tone: "info" | "success" | "warning" | "error";
  createdAt: number;
}

export function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function computeMagneticOffset(
  dx: number,
  dy: number,
  radius = 72,
  maxShift = 7,
): Offset2D {
  const safeRadius = Math.max(1, radius);
  const dist = Math.hypot(dx, dy);
  if (dist >= safeRadius || dist === 0) {
    return { x: 0, y: 0 };
  }
  const strength = 1 - dist / safeRadius;
  const eased = strength * (2 - strength);
  const scale = (maxShift * eased) / dist;
  return {
    x: Math.round(dx * scale * 100) / 100,
    y: Math.round(dy * scale * 100) / 100,
  };
}

export function computeDockScale(
  distancePx: number,
  maxScale = 1.46,
  radiusPx = 108,
): number {
  const d = Math.abs(distancePx);
  if (d >= radiusPx || radiusPx <= 0) return 1;
  const ratio = Math.cos((d / radiusPx) * (Math.PI / 2));
  return Math.round((1 + (maxScale - 1) * Math.max(0, ratio) ** 1.35) * 1000) / 1000;
}

export function computeTiltAngles(
  normX: number,
  normY: number,
  maxDeg = 4.5,
): TiltResult {
  const cap = Math.min(5, Math.max(0.5, maxDeg));
  const nx = Math.max(-1, Math.min(1, normX));
  const ny = Math.max(-1, Math.min(1, normY));
  return {
    rotateX: Math.round(-ny * cap * 100) / 100,
    rotateY: Math.round(nx * cap * 100) / 100,
    glowX: Math.round(((nx + 1) / 2) * 1000) / 10,
    glowY: Math.round(((ny + 1) / 2) * 1000) / 10,
  };
}

export function computeSmartPopoverPosition(
  anchor: { left: number; top: number; width: number; height: number },
  popover: { width: number; height: number },
  viewport: { width: number; height: number },
  preferred: PopoverPlacement = "bottom",
  gap = 8,
  margin = 10,
): { top: number; left: number; placement: PopoverPlacement } {
  const anchorRight = anchor.left + anchor.width;
  const anchorBottom = anchor.top + anchor.height;

  const fitsBottom = anchorBottom + gap + popover.height + margin <= viewport.height;
  const fitsTop = anchor.top - gap - popover.height - margin >= 0;
  const fitsRight = anchorRight + gap + popover.width + margin <= viewport.width;
  const fitsLeft = anchor.left - gap - popover.width - margin >= 0;

  let placement = preferred;
  if (preferred === "bottom" && !fitsBottom && fitsTop) placement = "top";
  else if (preferred === "top" && !fitsTop && fitsBottom) placement = "bottom";
  else if (preferred === "right" && !fitsRight && fitsLeft) placement = "left";
  else if (preferred === "left" && !fitsLeft && fitsRight) placement = "right";

  let top = 0;
  let left = 0;
  if (placement === "bottom") {
    top = anchorBottom + gap;
    left = anchor.left + (anchor.width - popover.width) / 2;
  } else if (placement === "top") {
    top = anchor.top - gap - popover.height;
    left = anchor.left + (anchor.width - popover.width) / 2;
  } else if (placement === "right") {
    left = anchorRight + gap;
    top = anchor.top + (anchor.height - popover.height) / 2;
  } else {
    left = anchor.left - gap - popover.width;
    top = anchor.top + (anchor.height - popover.height) / 2;
  }

  const maxLeft = Math.max(margin, viewport.width - popover.width - margin);
  const maxTop = Math.max(margin, viewport.height - popover.height - margin);
  return {
    top: Math.round(Math.max(margin, Math.min(maxTop, top))),
    left: Math.round(Math.max(margin, Math.min(maxLeft, left))),
    placement,
  };
}

export function filterCommandItems<T extends CommandPaletteItem>(
  items: T[],
  query: string,
): T[] {
  const clean = query.trim().toLowerCase();
  if (!clean) return items;
  const scored: Array<{ item: T; score: number }> = [];

  for (const item of items) {
    const hay = `${item.label} ${item.group} ${item.keywords ?? ""}`.toLowerCase();
    const idx = hay.indexOf(clean);
    if (idx >= 0) {
      scored.push({ item, score: 100 - Math.min(idx, 50) + (item.label.toLowerCase().startsWith(clean) ? 40 : 0) });
      continue;
    }
    // Ordered character subsequence fallback
    let qi = 0;
    for (let i = 0; i < hay.length && qi < clean.length; i += 1) {
      if (hay[i] === clean[qi]) qi += 1;
    }
    if (qi === clean.length) {
      scored.push({ item, score: 10 });
    }
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.map((entry) => entry.item);
}

export function normalizeMarqueeRect(
  start: Offset2D,
  current: Offset2D,
): RectBox {
  const left = Math.min(start.x, current.x);
  const top = Math.min(start.y, current.y);
  const right = Math.max(start.x, current.x);
  const bottom = Math.max(start.y, current.y);
  return {
    left,
    top,
    right,
    bottom,
    width: right - left,
    height: bottom - top,
  };
}

export function rectsIntersect(a: RectBox, b: RectBox): boolean {
  return a.left <= b.right && a.right >= b.left && a.top <= b.bottom && a.bottom >= b.top;
}

const MAX_TOASTS = 5;
let toasts: ToastItem[] = [];
const listeners = new Set<(next: ToastItem[]) => void>();
const timers = new Map<string, ReturnType<typeof setTimeout>>();

function emitToasts() {
  const snapshot = [...toasts];
  listeners.forEach((fn) => fn(snapshot));
}

export const toastBus = {
  getAll(): ToastItem[] {
    return [...toasts];
  },
  subscribe(listener: (next: ToastItem[]) => void): () => void {
    listeners.add(listener);
    listener([...toasts]);
    return () => {
      listeners.delete(listener);
    };
  },
  push(input: {
    title: string;
    description?: string;
    tone?: ToastItem["tone"];
    durationMs?: number;
  }): string {
    const id = `toast-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
    const nextItem: ToastItem = {
      id,
      title: input.title,
      description: input.description,
      tone: input.tone ?? "info",
      createdAt: Date.now(),
    };
    const nextList = [nextItem, ...toasts];
    if (nextList.length > MAX_TOASTS) {
      for (const dropped of nextList.slice(MAX_TOASTS)) {
        const tm = timers.get(dropped.id);
        if (tm) clearTimeout(tm);
        timers.delete(dropped.id);
      }
    }
    toasts = nextList.slice(0, MAX_TOASTS);
    emitToasts();

    const duration = input.durationMs ?? 3600;
    if (duration > 0) {
      const handle = setTimeout(() => this.dismiss(id), duration);
      timers.set(id, handle);
    }
    return id;
  },
  dismiss(id: string): void {
    const tm = timers.get(id);
    if (tm) {
      clearTimeout(tm);
      timers.delete(id);
    }
    const filtered = toasts.filter((t) => t.id !== id);
    if (filtered.length !== toasts.length) {
      toasts = filtered;
      emitToasts();
    }
  },
  clear(): void {
    timers.forEach((tm) => clearTimeout(tm));
    timers.clear();
    toasts = [];
    emitToasts();
  },
};

export const pushToast = (input: Parameters<typeof toastBus.push>[0]) => toastBus.push(input);
export const dismissToast = (id: string) => toastBus.dismiss(id);

export interface MorphOriginRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface MorphOriginTransform {
  dx: number;
  dy: number;
  scaleX: number;
  scaleY: number;
}

export function computeMorphOriginTransform(
  originRect: MorphOriginRect,
  targetRect: MorphOriginRect,
): MorphOriginTransform {
  const originCx = originRect.left + originRect.width / 2;
  const originCy = originRect.top + originRect.height / 2;
  const targetCx = targetRect.left + targetRect.width / 2;
  const targetCy = targetRect.top + targetRect.height / 2;
  const clampScale = (value: number) => Math.max(0.18, Math.min(1, Number.isFinite(value) ? value : 1));
  return {
    dx: Math.round((originCx - targetCx) * 10) / 10,
    dy: Math.round((originCy - targetCy) * 10) / 10,
    scaleX: Math.round(clampScale(originRect.width / Math.max(1, targetRect.width)) * 1000) / 1000,
    scaleY: Math.round(clampScale(originRect.height / Math.max(1, targetRect.height)) * 1000) / 1000,
  };
}

let lastMorphOrigin: { rect: MorphOriginRect; ts: number } | null = null;
let morphTrackerInstalled = false;

function captureMorphOrigin(el?: Element | null): void {
  if (!el) return;
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return;
  lastMorphOrigin = {
    rect: { left: r.left, top: r.top, width: r.width, height: r.height },
    ts: Date.now(),
  };
}

export function peekMorphOrigin(maxAgeMs = 900): MorphOriginRect | null {
  if (!lastMorphOrigin) return null;
  if (Date.now() - lastMorphOrigin.ts > maxAgeMs) return null;
  return lastMorphOrigin.rect;
}

function installMorphOriginTracker(): void {
  if (morphTrackerInstalled || typeof document === "undefined") return;
  morphTrackerInstalled = true;
  const record = (event: Event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const trigger = target.closest(
      "button, a, [role='button'], .destination-option, .catalog-destination, .destination-photo, .mini-route-map",
    );
    captureMorphOrigin(trigger ?? target);
  };
  document.addEventListener("pointerdown", record, { capture: true, passive: true });
  document.addEventListener("click", record, { capture: true, passive: true });
}

if (typeof document !== "undefined") {
  installMorphOriginTracker();
}
