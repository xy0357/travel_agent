import { Check, Copy, Download, Share2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  drawShareLongImage,
  renderShareLongImageBlob,
  type ShareScope,
} from "../lib/shareLongImage";
import { pushToast } from "../lib/motionPrimitives";
import { trapFocusOnTab } from "../lib/focusTrap";
import type { Itinerary } from "../types";
import { useMorphFlip } from "./motion";

export interface ShareCardDialogProps {
  open: boolean;
  itinerary: Itinerary;
  initialScope?: ShareScope;
  onClose: () => void;
}

export function ShareCardDialog({
  open,
  itinerary,
  initialScope = "all",
  onClose,
}: ShareCardDialogProps) {
  const anchorRef = useRef<HTMLSpanElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const { animateClose } = useMorphFlip(dialogRef, open);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const [scope, setScope] = useState<ShareScope>(initialScope);
  const [statusMsg, setStatusMsg] = useState<string>("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (open) {
      setScope(initialScope);
      setStatusMsg("");
    }
  }, [open, initialScope]);

  useEffect(() => {
    if (!open || !canvasRef.current) return;
    drawShareLongImage(canvasRef.current, itinerary, scope);
  }, [open, itinerary, scope]);

  useEffect(() => {
    if (!open) return;
    const previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const frame = window.requestAnimationFrame(() => {
      (closeBtnRef.current ?? dialogRef.current)?.focus();
    });
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.isComposing || event.keyCode === 229) return;
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        animateClose(() => onCloseRef.current());
      } else if (event.key === "Tab") {
        trapFocusOnTab(dialogRef.current, event);
      }
    };
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("keydown", onKeyDown, true);
      if (previousFocus?.isConnected) previousFocus.focus();
    };
  }, [open, animateClose]);

  const days = itinerary.days ?? [];
  const fileBase = (itinerary.title || itinerary.destination || "旅行行程")
    .replace(/[\\/:*?"<>|]/g, "_")
    .trim();
  const suffix = typeof scope === "number" ? `-第${scope + 1}天` : "-全程长图";
  const fileName = `${fileBase}${suffix}.png`;

  async function handleCopyImage() {
    setBusy(true);
    setStatusMsg("");
    try {
      const blob = await renderShareLongImageBlob(itinerary, scope);
      if (
        typeof navigator !== "undefined" &&
        navigator.clipboard &&
        "write" in navigator.clipboard &&
        typeof ClipboardItem !== "undefined"
      ) {
        await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
        setStatusMsg("已复制长图，可直接切到微信群 Ctrl+V 粘贴发送");
        pushToast({ title: "已复制分享长图", description: "可直接切到微信 Ctrl+V 发送", tone: "success" });
      } else {
        setStatusMsg("当前环境不支持直接写入图片剪贴板，请点击右侧下载长图 .png");
        pushToast({ title: "请改用下载长图 .png", tone: "info" });
      }
    } catch {
      setStatusMsg("浏览器限制了图片剪贴板权限，请点击右侧下载长图 .png 后发群");
      pushToast({ title: "图片剪贴板受限", description: "请点击右侧下载长图 .png", tone: "error" });
    } finally {
      setBusy(false);
    }
  }

  async function handleDownloadImage() {
    setBusy(true);
    try {
      const blob = await renderShareLongImageBlob(itinerary, scope);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = fileName;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setStatusMsg(`已开始下载 ${fileName}`);
      pushToast({ title: "已生成行程分享长图", description: fileName, tone: "success" });
    } catch {
      setStatusMsg("生成长图失败，请稍后重试");
      pushToast({ title: "生成长图失败", tone: "error" });
    } finally {
      setBusy(false);
    }
  }

  const dialog = open ? (
    <div
      className="share-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) animateClose(onClose);
      }}
    >
      <div
        ref={dialogRef}
        className="share-modal-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="微信群分享长图"
        tabIndex={-1}
      >
        <div className="share-modal-header">
          <div className="share-modal-title">
            <Share2 size={16} />
            <span>生成微信群分享长图</span>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="share-modal-close"
            onClick={() => animateClose(onClose)}
            aria-label="关闭分享长图弹窗"
          >
            <X size={16} />
          </button>
        </div>

        <div className="share-scope-tabs" role="tablist" aria-label="长图范围">
          <button
            type="button"
            role="tab"
            aria-selected={scope === "all"}
            className={scope === "all" ? "share-scope-tab active" : "share-scope-tab"}
            onClick={() => {
              setScope("all");
              setStatusMsg("");
            }}
          >
            全部行程
          </button>
          {days.map((_, idx) => (
            <button
              key={idx}
              type="button"
              role="tab"
              aria-selected={scope === idx}
              className={scope === idx ? "share-scope-tab active" : "share-scope-tab"}
              onClick={() => {
                setScope(idx);
                setStatusMsg("");
              }}
            >
              第 {idx + 1} 天
            </button>
          ))}
        </div>

        <div className="share-preview-stage">
          <canvas ref={canvasRef} className="share-preview-canvas" />
        </div>

        {statusMsg && (
          <div className="share-modal-status" role="status">
            <Check size={14} />
            <span>{statusMsg}</span>
          </div>
        )}

        <div className="share-modal-actions">
          <button
            type="button"
            className="share-btn-primary"
            disabled={busy}
            onClick={() => void handleCopyImage()}
          >
            <Copy size={14} />
            一键复制图片
          </button>
          <button
            type="button"
            className="share-btn-secondary"
            disabled={busy}
            onClick={() => void handleDownloadImage()}
          >
            <Download size={14} />
            下载长图 .png
          </button>
        </div>
      </div>
    </div>
  ) : null;

  const portalTarget =
    typeof document !== "undefined"
      ? (anchorRef.current?.closest("dialog[open]") as HTMLElement | null) ?? document.body
      : null;

  return (
    <>
      <span ref={anchorRef} hidden aria-hidden="true" />
      {dialog && (portalTarget ? createPortal(dialog, portalTarget) : dialog)}
    </>
  );
}
