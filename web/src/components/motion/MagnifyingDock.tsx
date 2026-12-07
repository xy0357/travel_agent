import { ChevronDown, ChevronUp, Sparkles } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { MouseEvent, ReactNode } from "react";
import { computeDockScale, prefersReducedMotion } from "../../lib/motionPrimitives";

export interface DockActionItem {
  id: string;
  label: string;
  icon: ReactNode;
  active?: boolean;
  badge?: string | number;
  disabled?: boolean;
  onClick: () => void;
}

export function MagnifyingDock({
  items,
  placement = "center",
  defaultCollapsed = false,
}: {
  items: DockActionItem[];
  placement?: "center" | "chat-corner";
  defaultCollapsed?: boolean;
}) {
  const [mouseX, setMouseX] = useState<number | null>(null);
  const [collapsed, setCollapsed] = useState(defaultCollapsed);
  const itemRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  useEffect(() => {
    setCollapsed(defaultCollapsed);
  }, [defaultCollapsed]);

  if (items.length === 0) return null;

  const handleMouseMove = (event: MouseEvent<HTMLDivElement>) => {
    if (prefersReducedMotion()) return;
    setMouseX(event.clientX);
  };

  return (
    <nav
      className={`magnifying-dock-shell ${placement === "chat-corner" ? "is-chat-corner" : ""} ${collapsed ? "is-collapsed" : ""}`.trim()}
      aria-label="快捷悬浮 Dock"
      onMouseMove={handleMouseMove}
      onMouseLeave={() => setMouseX(null)}
    >
      {!collapsed && (
        <div className="magnifying-dock-items">
          {items.map((item) => {
            let scale = 1;
            const el = itemRefs.current[item.id];
            if (!item.disabled && mouseX !== null && el) {
              const rect = el.getBoundingClientRect();
              const center = rect.left + rect.width / 2;
              scale = computeDockScale(mouseX - center, 1.42, 96);
            }
            const liftPx = Math.round((scale - 1) * 14);
            return (
              <button
                key={item.id}
                ref={(node) => {
                  itemRefs.current[item.id] = node;
                }}
                type="button"
                disabled={item.disabled}
                aria-label={item.label}
                className={`magnifying-dock-btn ${item.active ? "is-active" : ""}`.trim()}
                style={
                  scale > 1.01
                    ? { transform: `translateY(${-liftPx}px) scale(${scale})` }
                    : undefined
                }
                onClick={item.onClick}
              >
                {item.icon}
                <span className="magnifying-dock-tooltip">{item.label}</span>
                {item.badge !== undefined && item.badge !== "" && (
                  <span className="magnifying-dock-badge">{item.badge}</span>
                )}
              </button>
            );
          })}
        </div>
      )}
      {!collapsed && <span className="magnifying-dock-divider" aria-hidden="true" />}
      <button
        type="button"
        className="magnifying-dock-toggle"
        onClick={() => setCollapsed((v) => !v)}
        title={collapsed ? "展开快捷 Dock" : "收起快捷 Dock"}
        aria-label={collapsed ? "展开快捷 Dock" : "收起快捷 Dock"}
      >
        {collapsed ? (
          <>
            <Sparkles size={13} />
            <ChevronUp size={13} />
          </>
        ) : (
          <ChevronDown size={15} />
        )}
      </button>
    </nav>
  );
}
