import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent, ReactNode } from "react";
import { createPortal } from "react-dom";
import { computeSmartPopoverPosition } from "../../lib/motionPrimitives";

export interface ContextMenuAction {
  id: string;
  label: string;
  icon?: ReactNode;
  danger?: boolean;
  disabled?: boolean;
  dividerBefore?: boolean;
  onSelect: () => void;
}

export function ContextMenu({
  actions,
  children,
  className = "",
  ariaLabel = "快捷上下文菜单",
}: {
  actions: ContextMenuAction[];
  children: ReactNode;
  className?: string;
  ariaLabel?: string;
}) {
  const [coords, setCoords] = useState<{ x: number; y: number } | null>(null);
  const [pos, setPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const containerRef = useRef<HTMLDivElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useLayoutEffect(() => {
    if (!coords || !menuRef.current) return;
    const rect = menuRef.current.getBoundingClientRect();
    const placed = computeSmartPopoverPosition(
      {
        left: coords.x,
        top: coords.y,
        width: 0,
        height: 0,
      },
      { width: rect.width || 190, height: rect.height || 180 },
      { width: window.innerWidth, height: window.innerHeight },
      "bottom",
      4,
      10,
    );
    setPos({ top: placed.top, left: placed.left });
  }, [coords]);

  useEffect(() => {
    if (!coords) return;
    const close = () => setCoords(null);
    const onMouseDown = (e: MouseEvent) => {
      if (menuRef.current?.contains(e.target as Node)) return;
      setCoords(null);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        setCoords(null);
      }
    };
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [coords]);

  const handleContextMenu = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (actions.length === 0) return;
    event.preventDefault();
    event.stopPropagation();
    setCoords({ x: event.clientX, y: event.clientY });
  };

  const menuPanel = coords ? (
    <div
      ref={menuRef}
      className="context-menu-panel"
      role="menu"
      aria-label={ariaLabel}
      style={{ top: `${pos.top}px`, left: `${pos.left}px` }}
    >
      {actions.map((action) => (
        <div key={action.id}>
          {action.dividerBefore && <div className="context-menu-divider" role="separator" />}
          <button
            type="button"
            role="menuitem"
            disabled={action.disabled}
            className={`context-menu-item ${action.danger ? "is-danger" : ""}`.trim()}
            onClick={() => {
              setCoords(null);
              action.onSelect();
            }}
          >
            {action.icon && <span aria-hidden="true">{action.icon}</span>}
            <span>{action.label}</span>
          </button>
        </div>
      ))}
    </div>
  ) : null;

  const portalTarget =
    typeof document !== "undefined"
      ? (containerRef.current?.closest("dialog[open]") as HTMLElement | null) ?? document.body
      : null;

  return (
    <div ref={containerRef} className={className} onContextMenu={handleContextMenu}>
      {children}
      {menuPanel && (portalTarget ? createPortal(menuPanel, portalTarget) : menuPanel)}
    </div>
  );
}
