import { CornerDownLeft, Search } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { filterCommandItems, type CommandPaletteItem } from "../../lib/motionPrimitives";
import { trapFocusOnTab } from "../../lib/focusTrap";
import { useMorphFlip } from "./MorphDialog";

export interface CommandEntry extends CommandPaletteItem {
  icon?: ReactNode;
  onSelect: () => void;
}

export function CommandPalette({
  open,
  items,
  onClose,
}: {
  open: boolean;
  items: CommandEntry[];
  onClose: () => void;
}) {
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const { animateClose } = useMorphFlip(panelRef, open);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const filtered = useMemo(() => filterCommandItems(items, query), [items, query]);

  useEffect(() => {
    if (!open) return;
    const previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setQuery("");
    setActiveIndex(0);
    const frame = window.requestAnimationFrame(() => inputRef.current?.focus());
    const isImeComposing = (event: {
      isComposing?: boolean;
      keyCode?: number;
      nativeEvent?: { isComposing?: boolean; keyCode?: number };
    }) =>
      Boolean(
        event.isComposing ||
          event.nativeEvent?.isComposing ||
          event.keyCode === 229 ||
          event.nativeEvent?.keyCode === 229,
      );
    const onEscape = (event: KeyboardEvent) => {
      if (isImeComposing(event)) return;
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        animateClose(() => onCloseRef.current());
      } else if (event.key === "Tab") {
        trapFocusOnTab(panelRef.current, event);
      }
    };
    document.addEventListener("keydown", onEscape, true);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("keydown", onEscape, true);
      if (previousFocus?.isConnected) previousFocus.focus();
    };
  }, [open, animateClose]);

  useEffect(() => {
    setActiveIndex((idx) => Math.min(idx, Math.max(0, filtered.length - 1)));
  }, [filtered.length]);

  if (!open) return null;

  const grouped = new Map<string, CommandEntry[]>();
  for (const item of filtered) {
    const bucket = grouped.get(item.group) ?? [];
    bucket.push(item);
    grouped.set(item.group, bucket);
  }

  let flatIndex = -1;

  return (
    <div
      className="command-palette-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) animateClose(onClose);
      }}
    >
      <div
        ref={panelRef}
        className="command-palette-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="全局命令面板"
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing || e.keyCode === 229) return;
          if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            animateClose(onClose);
          } else if (e.key === "ArrowDown") {
            e.preventDefault();
            setActiveIndex((i) => (filtered.length ? (i + 1) % filtered.length : 0));
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            setActiveIndex((i) =>
              filtered.length ? (i - 1 + filtered.length) % filtered.length : 0,
            );
          } else if (e.key === "Enter" && filtered[activeIndex]) {
            e.preventDefault();
            filtered[activeIndex].onSelect();
            onClose();
          }
        }}
      >
        <div className="command-palette-input-row">
          <Search size={16} aria-hidden="true" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索命令、切换视图、直呼 @工具或切换历史旅程…"
            aria-label="搜索命令或跳转目标"
          />
          <kbd className="command-palette-kbd">ESC</kbd>
        </div>

        <div className="command-palette-list" role="listbox" aria-label="可用命令列表">
          {filtered.length === 0 ? (
            <div className="command-palette-empty">未找到匹配的命令或会话</div>
          ) : (
            Array.from(grouped.entries()).map(([group, rows]) => (
              <div key={group}>
                <div className="command-palette-group">{group}</div>
                {rows.map((item) => {
                  flatIndex += 1;
                  const idx = flatIndex;
                  const isActive = idx === activeIndex;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="option"
                      aria-selected={isActive}
                      className={`command-palette-item ${isActive ? "is-active" : ""}`.trim()}
                      onMouseEnter={() => setActiveIndex(idx)}
                      onClick={() => {
                        item.onSelect();
                        onClose();
                      }}
                    >
                      <span className="command-palette-item-left">
                        {item.icon}
                        <span>{item.label}</span>
                      </span>
                      {item.shortcut ? (
                        <kbd className="command-palette-kbd">{item.shortcut}</kbd>
                      ) : isActive ? (
                        <CornerDownLeft size={13} aria-hidden="true" />
                      ) : null}
                    </button>
                  );
                })}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
