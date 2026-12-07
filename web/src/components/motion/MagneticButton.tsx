import { useRef, useState } from "react";
import type { ButtonHTMLAttributes, MouseEvent, ReactNode } from "react";
import { computeMagneticOffset, prefersReducedMotion } from "../../lib/motionPrimitives";

export interface MagneticButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  children: ReactNode;
  pullRadius?: number;
  maxShift?: number;
}

export function MagneticButton({
  children,
  className = "",
  pullRadius = 72,
  maxShift = 6,
  style,
  onMouseMove,
  onMouseLeave,
  ...rest
}: MagneticButtonProps) {
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const [offset, setOffset] = useState({ x: 0, y: 0 });

  const handleMove = (event: MouseEvent<HTMLButtonElement>) => {
    onMouseMove?.(event);
    if (rest.disabled || prefersReducedMotion() || !btnRef.current) return;
    const rect = btnRef.current.getBoundingClientRect();
    const dx = event.clientX - (rect.left + rect.width / 2);
    const dy = event.clientY - (rect.top + rect.height / 2);
    setOffset(computeMagneticOffset(dx, dy, pullRadius, maxShift));
  };

  const handleLeave = (event: MouseEvent<HTMLButtonElement>) => {
    onMouseLeave?.(event);
    setOffset({ x: 0, y: 0 });
  };

  return (
    <button
      ref={btnRef}
      {...rest}
      className={`magnetic-btn ${className}`.trim()}
      style={{
        ...style,
        transform:
          offset.x === 0 && offset.y === 0
            ? undefined
            : `translate3d(${offset.x}px, ${offset.y}px, 0)`,
      }}
      onMouseMove={handleMove}
      onMouseLeave={handleLeave}
    >
      {children}
    </button>
  );
}
