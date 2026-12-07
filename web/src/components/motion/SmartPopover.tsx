import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { createPortal } from "react-dom";
import { computeSmartPopoverPosition, type PopoverPlacement } from "../../lib/motionPrimitives";

export function SmartPopover({
  trigger,
  children,
  preferred = "bottom",
  ariaLabel = "详情浮层",
  className = "",
}: {
  trigger: (args: { open: boolean; toggle: () => void; close: () => void }) => ReactNode;
  children: ReactNode | ((args: { close: () => void }) => ReactNode);
  preferred?: PopoverPlacement;
  ariaLabel?: string;
  className?: string;
}) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number; placement: PopoverPlacement }>({
    top: -9999,
    left: -9999,
    placement: preferred,
  });
  const anchorRef = useRef<HTMLDivElement | null>(null);
  const popRef = useRef<HTMLDivElement | null>(null);

  useLayoutEffect(() => {
    if (!open || !anchorRef.current || !popRef.current) return;

    const reposition = () => {
      if (!anchorRef.current || !popRef.current) return;
      const a = anchorRef.current.getBoundingClientRect();
      const p = popRef.current.getBoundingClientRect();
      const result = computeSmartPopoverPosition(
        { left: a.left, top: a.top, width: a.width, height: a.height },
        { width: p.width || 240, height: p.height || 120 },
        { width: window.innerWidth, height: window.innerHeight },
        preferred,
        8,
        12,
      );
      setPos(result);
    };

    reposition();
    window.addEventListener("resize", reposition);
    window.addEventListener("scroll", reposition, true);
    return () => {
      window.removeEventListener("resize", reposition);
      window.removeEventListener("scroll", reposition, true);
    };
  }, [open, preferred]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (anchorRef.current?.contains(target) || popRef.current?.contains(target)) return;
      setOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown, true);
    };
  }, [open]);

  const close = () => setOpen(false);
  const content = typeof children === "function" ? children({ close }) : children;

  const panel = open ? (
    <div
      ref={popRef}
      role="dialog"
      aria-label={ariaLabel}
      className={`smart-popover-panel is-${pos.placement}`}
      style={{ top: `${pos.top}px`, left: `${pos.left}px` }}
    >
      {content}
    </div>
  ) : null;

  const portalTarget =
    typeof document !== "undefined"
      ? (anchorRef.current?.closest("dialog[open]") as HTMLElement | null) ?? document.body
      : null;

  return (
    <div ref={anchorRef} className={`smart-popover-anchor ${className}`.trim()}>
      {trigger({ open, toggle: () => setOpen((v) => !v), close })}
      {panel && (portalTarget ? createPortal(panel, portalTarget) : panel)}
    </div>
  );
}
