export function SkeletonLine({
  width = "100%",
  height = "12px",
}: {
  width?: string;
  height?: string;
}) {
  return <span className="motion-skeleton" style={{ display: "block", width, height }} aria-hidden="true" />;
}

export function SkeletonCard({ lines = 3 }: { lines?: number }) {
  return (
    <div className="motion-skeleton-card" aria-hidden="true">
      <SkeletonLine width="46%" height="14px" />
      {Array.from({ length: Math.max(1, lines - 1) }).map((_, idx) => (
        <SkeletonLine
          key={idx}
          width={idx === lines - 2 ? "68%" : "94%"}
          height="11px"
        />
      ))}
    </div>
  );
}
