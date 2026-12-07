import { X } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { dismissToast, toastBus, type ToastItem } from "../../lib/motionPrimitives";

type PopoverEl = HTMLElement & {
  showPopover?: () => void;
  hidePopover?: () => void;
  matches: (selector: string) => boolean;
};

function findActiveModalDialog(): Element | null {
  if (typeof document === "undefined") return null;
  const dialogs = document.querySelectorAll("dialog[open]");
  return dialogs.length > 0 ? dialogs[dialogs.length - 1] : null;
}

export function ToastStack() {
  const [items, setItems] = useState<ToastItem[]>(() => toastBus.getAll());
  const [portalHost, setPortalHost] = useState<Element | null>(() => findActiveModalDialog());
  const stackRef = useRef<HTMLElement | null>(null);

  useEffect(() => toastBus.subscribe(setItems), []);

  useEffect(() => {
    if (typeof document === "undefined" || typeof window === "undefined") return;
    const syncHost = () => setPortalHost(findActiveModalDialog());
    syncHost();
    window.addEventListener("workbench:dialog-change", syncHost);
    const observer =
      typeof MutationObserver === "function"
        ? new MutationObserver(syncHost)
        : null;
    observer?.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["open"],
    });
    return () => {
      window.removeEventListener("workbench:dialog-change", syncHost);
      observer?.disconnect();
    };
  }, []);

  useLayoutEffect(() => {
    const el = stackRef.current as PopoverEl | null;
    if (!el || typeof el.showPopover !== "function") return;
    if (items.length > 0) {
      try {
        if (typeof el.hidePopover === "function") {
          try {
            if (el.matches(":popover-open")) el.hidePopover();
          } catch {
            /* Ignore unsupported :popover-open selector */
          }
        }
        el.showPopover();
      } catch {
        /* Fallback cleanly when Popover API is unavailable */
      }
    } else if (typeof el.hidePopover === "function") {
      try {
        el.hidePopover();
      } catch {
        /* Ignore already hidden popover */
      }
    }
  }, [items, portalHost]);

  if (items.length === 0) return null;

  const content = (
    <section
      ref={stackRef}
      className="toast-stack"
      aria-live="polite"
      aria-label="系统消息通知"
      {...({ popover: "manual" } as Record<string, unknown>)}
    >
      {items.map((item) => (
        <article key={item.id} className={`toast-card tone-${item.tone}`}>
          <div className="toast-copy">
            <strong>{item.title}</strong>
            {item.description && <span>{item.description}</span>}
          </div>
          <button
            type="button"
            className="toast-close"
            onClick={() => dismissToast(item.id)}
            aria-label="关闭通知"
          >
            <X size={14} />
          </button>
        </article>
      ))}
    </section>
  );

  return portalHost ? createPortal(content, portalHost) : content;
}
