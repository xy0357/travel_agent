import { useEffect, useRef } from "react";
import type { ReactNode } from "react";
import { X } from "lucide-react";
import { useMorphFlip } from "./motion";

export function WorkbenchDialog({ title, onClose, canClose, children, className = "", id }: {
  title: string;
  onClose: () => void;
  canClose?: () => boolean;
  children: ReactNode;
  className?: string;
  id?: string;
}) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const { animateClose } = useMorphFlip(dialogRef, true);
  const handleCloseRequest = () => {
    if (canClose && !canClose()) return;
    animateClose(onClose);
  };
  useEffect(() => {
    const dialog = dialogRef.current;
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    dialog?.showModal();
    if (typeof window !== "undefined") {
      window.dispatchEvent(new Event("workbench:dialog-change"));
    }
    return () => {
      dialog?.close();
      if (typeof window !== "undefined") {
        window.dispatchEvent(new Event("workbench:dialog-change"));
      }
      if (previousFocus?.isConnected) previousFocus.focus();
    };
  }, []);
  return (
    <dialog ref={dialogRef} id={id} className={`workbench-dialog ${className}`} aria-label={title}
      onCancel={(event) => { event.preventDefault(); handleCloseRequest(); }}
      onKeyDown={(event) => {
        if (event.nativeEvent.isComposing || event.keyCode === 229) return;
        if (event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          handleCloseRequest();
        }
      }}
      onClick={(event) => { if (event.target === event.currentTarget) handleCloseRequest(); }}>
      <header className="dialog-header"><h2>{title}</h2><button className="icon-button" onClick={handleCloseRequest} aria-label={`关闭${title}`}><X size={18} /></button></header>
      {children}
    </dialog>
  );
}
