import { ChevronRight, Sliders } from "lucide-react";
import { useState } from "react";
import type { ReactNode } from "react";

export function ExpandableToolbar({
  label = "快捷工具",
  defaultOpen = false,
  children,
}: {
  label?: string;
  defaultOpen?: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="expandable-toolbar">
      <button
        type="button"
        className="expandable-toolbar-trigger"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <Sliders size={12} aria-hidden="true" />
        <span>{label}</span>
        <ChevronRight
          size={12}
          aria-hidden="true"
          style={{
            transform: open ? "rotate(90deg)" : undefined,
            transition: "transform 180ms ease",
          }}
        />
      </button>
      <div className={`expandable-toolbar-tray ${open ? "is-open" : ""}`.trim()} aria-hidden={!open}>
        {children}
      </div>
    </div>
  );
}
