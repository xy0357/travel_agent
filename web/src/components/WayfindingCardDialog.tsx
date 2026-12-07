import { Check, Copy, ExternalLink, Moon, Sun, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { buildWayfindingCard } from "../lib/wayfinding";
import { trapFocusOnTab } from "../lib/focusTrap";
import type { GeoPoint } from "../types";
import { useMorphFlip } from "./motion";

export interface WayfindingCardDialogProps {
  open: boolean;
  item: {
    title: string;
    location?: string;
    start?: string;
    end?: string;
    geo?: GeoPoint;
    coordinateSystem?: "GCJ-02" | "WGS84";
  } | null;
  destination: string;
  dayLabel?: string;
  onClose: () => void;
}

export function WayfindingCardDialog({
  open,
  item,
  destination,
  dayLabel = "",
  onClose,
}: WayfindingCardDialogProps) {
  const anchorRef = useRef<HTMLSpanElement | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const { animateClose } = useMorphFlip(cardRef, open);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const hasItem = Boolean(item);
  const [darkContrast, setDarkContrast] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => () => {
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    setCopied(false);
  }, [open, item?.title, item?.location]);

  useEffect(() => {
    if (!open || !hasItem) return;
    const previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const frame = window.requestAnimationFrame(() => {
      (closeBtnRef.current ?? cardRef.current)?.focus();
    });
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.isComposing || event.keyCode === 229) return;
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        animateClose(() => onCloseRef.current());
      } else if (event.key === "Tab") {
        trapFocusOnTab(cardRef.current, event);
      }
    };
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("keydown", onKeyDown, true);
      if (previousFocus?.isConnected) previousFocus.focus();
    };
  }, [open, hasItem, animateClose]);

  const portalTarget =
    typeof document !== "undefined"
      ? (anchorRef.current?.closest("dialog[open]") as HTMLElement | null) ?? document.body
      : null;

  if (!open || !item) {
    return <span ref={anchorRef} hidden aria-hidden="true" />;
  }

  const card = buildWayfindingCard(item, destination, dayLabel);

  async function handleCopy() {
    try {
      await navigator.clipboard?.writeText(`${card.title}\n${card.address}`);
      setCopied(true);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => {
        copyTimerRef.current = null;
        setCopied(false);
      }, 1800);
    } catch {
      setCopied(false);
    }
  }

  const overlay = (
    <div
      className="wayfinding-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) animateClose(onClose);
      }}
    >
      <div
        ref={cardRef}
        className={`wayfinding-card ${darkContrast ? "is-night" : "is-day"}`}
        role="dialog"
        aria-modal="true"
        aria-label="全屏大字问路卡"
        tabIndex={-1}
      >
        <div className="wayfinding-topbar">
          <span className="wayfinding-lang-pill">{card.languageLabel}</span>
          <div className="wayfinding-top-actions">
            <button
              type="button"
              className="wayfinding-contrast-btn"
              onClick={() => setDarkContrast((v) => !v)}
              aria-pressed={darkContrast}
            >
              {darkContrast ? <Sun size={15} /> : <Moon size={15} />}
              {darkContrast ? "日间白底" : "夜间高对比"}
            </button>
            <button
              ref={closeBtnRef}
              type="button"
              className="wayfinding-close-btn"
              onClick={() => animateClose(onClose)}
              aria-label="关闭问路卡"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        <div className="wayfinding-phrase-box">
          <p className="wayfinding-phrase">{card.politePhrase}</p>
          <small>{card.localHint}</small>
        </div>

        <div className="wayfinding-main">
          {(card.dayLabel || card.timeRange) && (
            <div className="wayfinding-meta">
              {[card.dayLabel, card.timeRange].filter(Boolean).join(" · ")}
            </div>
          )}
          <h2 className="wayfinding-big-title">{card.title}</h2>
          <p className="wayfinding-address">{card.address}</p>
        </div>

        <div className="wayfinding-actions">
          <button type="button" className="wayfinding-action-primary" onClick={() => void handleCopy()}>
            {copied ? <Check size={16} /> : <Copy size={16} />}
            {copied ? "已复制地名与地址" : "复制地址"}
          </button>
          <a
            href={card.navigationUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="wayfinding-action-link"
          >
            高德地图
            <ExternalLink size={14} />
          </a>
          <a
            href={card.googleMapsUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="wayfinding-action-link"
          >
            Google Maps
            <ExternalLink size={14} />
          </a>
        </div>
      </div>
    </div>
  );

  return (
    <>
      <span ref={anchorRef} hidden aria-hidden="true" />
      {portalTarget ? createPortal(overlay, portalTarget) : overlay}
    </>
  );
}
