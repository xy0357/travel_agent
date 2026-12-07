import { X } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef } from "react";
import type { ReactNode, RefObject } from "react";
import { createPortal } from "react-dom";
import { trapFocusOnTab } from "../../lib/focusTrap";
import {
  computeMorphOriginTransform,
  peekMorphOrigin,
  prefersReducedMotion,
  type MorphOriginRect,
} from "../../lib/motionPrimitives";

function clearPanelStyles(panel: HTMLElement) {
  panel.style.willChange = "";
  panel.style.transition = "";
  panel.style.transform = "";
  panel.style.opacity = "";
}

export function useMorphFlip<T extends HTMLElement>(
  panelRef: RefObject<T | null>,
  open: boolean,
  explicitOriginRect?: MorphOriginRect | null,
) {
  const originRef = useRef<MorphOriginRect | null>(null);
  const closingRef = useRef(false);

  useLayoutEffect(() => {
    if (!open) {
      closingRef.current = false;
      return;
    }
    const panel = panelRef.current;
    if (!panel) return;
    const origin = explicitOriginRect ?? peekMorphOrigin(1200);
    originRef.current = origin;
    closingRef.current = false;
    if (!origin || prefersReducedMotion()) return;

    const target = panel.getBoundingClientRect();
    if (!target.width || !target.height) return;
    const { dx, dy, scaleX, scaleY } = computeMorphOriginTransform(origin, {
      left: target.left,
      top: target.top,
      width: target.width,
      height: target.height,
    });

    panel.style.willChange = "transform, opacity";
    panel.style.transition = "none";
    panel.style.transform = `translate3d(${dx}px, ${dy}px, 0) scale(${scaleX}, ${scaleY})`;
    panel.style.opacity = "0.38";
    void panel.offsetHeight;

    let cleanTimer = 0;
    const frame = window.requestAnimationFrame(() => {
      if (!panelRef.current) return;
      panelRef.current.style.transition =
        "transform 340ms cubic-bezier(0.22, 1, 0.36, 1), opacity 220ms ease";
      panelRef.current.style.transform = "translate3d(0, 0, 0) scale(1, 1)";
      panelRef.current.style.opacity = "1";
      cleanTimer = window.setTimeout(() => {
        if (!panelRef.current) return;
        panelRef.current.style.willChange = "";
        panelRef.current.style.transition = "";
        panelRef.current.style.transform = "";
        panelRef.current.style.opacity = "";
      }, 360);
    });

    return () => {
      window.cancelAnimationFrame(frame);
      if (cleanTimer) window.clearTimeout(cleanTimer);
    };
  }, [open, panelRef, explicitOriginRect]);

  const animateClose = useCallback(
    (onDone: () => void) => {
      if (closingRef.current) return;
      closingRef.current = true;
      const panel = panelRef.current;
      const origin = originRef.current;
      if (!panel || !origin || prefersReducedMotion()) {
        onDone();
        Promise.resolve().then(() => {
          if (panelRef.current?.isConnected) closingRef.current = false;
        });
        return;
      }

      const target = panel.getBoundingClientRect();
      if (!target.width || !target.height) {
        onDone();
        Promise.resolve().then(() => {
          if (panelRef.current?.isConnected) closingRef.current = false;
        });
        return;
      }
      const { dx, dy, scaleX, scaleY } = computeMorphOriginTransform(origin, {
        left: target.left,
        top: target.top,
        width: target.width,
        height: target.height,
      });

      panel.style.willChange = "transform, opacity";
      panel.style.transition =
        "transform 210ms cubic-bezier(0.4, 0, 0.2, 1), opacity 180ms ease";
      panel.style.transform = `translate3d(${dx}px, ${dy}px, 0) scale(${scaleX}, ${scaleY})`;
      panel.style.opacity = "0.2";

      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        onDone();
        window.requestAnimationFrame(() => {
          if (panelRef.current?.isConnected) {
            clearPanelStyles(panelRef.current);
            closingRef.current = false;
          }
        });
      };
      panel.addEventListener("transitionend", finish, { once: true });
      window.setTimeout(finish, 230);
    },
    [panelRef],
  );

  return { animateClose };
}

export function MorphDialog({
  open,
  title,
  subtitle,
  ariaLabel,
  onClose,
  originRect,
  maxWidth = "640px",
  className = "",
  children,
}: {
  open: boolean;
  title?: ReactNode;
  subtitle?: ReactNode;
  ariaLabel: string;
  onClose: () => void;
  originRect?: MorphOriginRect | null;
  maxWidth?: string;
  className?: string;
  children: ReactNode;
}) {
  const anchorRef = useRef<HTMLSpanElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const { animateClose } = useMorphFlip(panelRef, open, originRect);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const frame = window.requestAnimationFrame(() => {
      (closeBtnRef.current ?? panelRef.current)?.focus();
    });
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.isComposing || event.keyCode === 229) return;
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        animateClose(() => onCloseRef.current());
      } else if (event.key === "Tab") {
        trapFocusOnTab(panelRef.current, event);
      }
    };
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("keydown", onKeyDown, true);
      if (previousFocus?.isConnected) previousFocus.focus();
    };
  }, [open, animateClose]);

  const portalTarget =
    typeof document !== "undefined"
      ? (anchorRef.current?.closest("dialog[open]") as HTMLElement | null) ?? document.body
      : null;

  const dialogContent = open ? (
    <div
      className="morph-dialog-backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) animateClose(onClose);
      }}
    >
      <div
        ref={panelRef}
        className={`morph-dialog-panel ${className}`.trim()}
        role="dialog"
        aria-modal="true"
        aria-label={ariaLabel}
        tabIndex={-1}
        style={{ maxWidth }}
      >
        {(title || subtitle) && (
          <header className="morph-dialog-header">
            <div>
              {title && <h3>{title}</h3>}
              {subtitle && <p>{subtitle}</p>}
            </div>
            <button
              ref={closeBtnRef}
              type="button"
              className="morph-dialog-close"
              aria-label="关闭窗口"
              onClick={() => animateClose(onClose)}
            >
              <X size={17} />
            </button>
          </header>
        )}
        <div className="morph-dialog-body">{children}</div>
      </div>
    </div>
  ) : null;

  return (
    <>
      <span ref={anchorRef} hidden aria-hidden="true" />
      {dialogContent && (portalTarget ? createPortal(dialogContent, portalTarget) : dialogContent)}
    </>
  );
}
