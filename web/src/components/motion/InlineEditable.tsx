import { Pencil } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";

export function InlineEditable({
  value,
  placeholder = "点击编辑",
  multiline = false,
  disabled = false,
  className = "",
  ariaLabel = "行内编辑",
  onCommit,
}: {
  value: string;
  placeholder?: string;
  multiline?: boolean;
  disabled?: boolean;
  className?: string;
  ariaLabel?: string;
  onCommit: (nextValue: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(value);
  const inputRef = useRef<HTMLInputElement | HTMLTextAreaElement | null>(null);

  useEffect(() => {
    if (!editing) setDraft(value);
  }, [value, editing]);

  useEffect(() => {
    if (editing) {
      inputRef.current?.focus();
      inputRef.current?.select();
    }
  }, [editing]);

  const commit = () => {
    const trimmed = draft.trim();
    setEditing(false);
    if (trimmed && trimmed !== value) {
      onCommit(trimmed);
    } else {
      setDraft(value);
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing || event.keyCode === 229) {
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      event.nativeEvent.stopImmediatePropagation?.();
      setDraft(value);
      setEditing(false);
    } else if (event.key === "Enter" && (!multiline || event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      commit();
    }
  };

  if (editing) {
    return multiline ? (
      <textarea
        ref={(el) => {
          inputRef.current = el;
        }}
        className={`inline-editable-input ${className}`.trim()}
        value={draft}
        rows={2}
        aria-label={ariaLabel}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={handleKeyDown}
        onClick={(e) => e.stopPropagation()}
      />
    ) : (
      <input
        ref={(el) => {
          inputRef.current = el;
        }}
        type="text"
        className={`inline-editable-input ${className}`.trim()}
        value={draft}
        aria-label={ariaLabel}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={handleKeyDown}
        onClick={(e) => e.stopPropagation()}
      />
    );
  }

  if (disabled) {
    return <span className={className}>{value || placeholder}</span>;
  }

  return (
    <button
      type="button"
      className={`inline-editable-btn ${className}`.trim()}
      aria-label={ariaLabel}
      title="点击进行行内编辑"
      onClick={(e) => {
        e.stopPropagation();
        setEditing(true);
      }}
    >
      <span>{value || placeholder}</span>
      <Pencil size={12} className="inline-editable-icon" aria-hidden="true" />
    </button>
  );
}
