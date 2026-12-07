export function AnimatedProgress({
  percent,
  danger = false,
  ariaLabel = "进度条",
  className = "",
}: {
  percent: number;
  danger?: boolean;
  ariaLabel?: string;
  className?: string;
}) {
  const clamped = Math.max(0, Math.min(100, Number.isFinite(percent) ? percent : 0));

  return (
    <div
      className={`animated-progress-track ${className}`.trim()}
      role="progressbar"
      aria-label={ariaLabel}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(clamped)}
    >
      <div
        className={`animated-progress-fill ${danger ? "is-danger" : ""}`.trim()}
        style={{ width: `${clamped}%` }}
      />
    </div>
  );
}
