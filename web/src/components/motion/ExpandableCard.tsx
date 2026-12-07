import { ChevronDown } from "lucide-react";
import { useState } from "react";
import type { ReactNode } from "react";

export function ExpandableCard({
  title,
  subtitle,
  badge,
  defaultExpanded = false,
  className = "",
  children,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  badge?: ReactNode;
  defaultExpanded?: boolean;
  className?: string;
  children: ReactNode;
}) {
  const [expanded, setExpanded] = useState(defaultExpanded);

  return (
    <section className={`expandable-card ${expanded ? "is-expanded" : ""} ${className}`.trim()}>
      <button
        type="button"
        className="expandable-card-head"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
      >
        <div className="expandable-card-titles">
          <div className="expandable-card-title-row">
            <strong>{title}</strong>
            {badge}
          </div>
          {subtitle && <span className="expandable-card-subtitle">{subtitle}</span>}
        </div>
        <ChevronDown size={15} className="expandable-card-chevron" aria-hidden="true" />
      </button>
      <div
        className={`expandable-card-body ${expanded ? "is-open" : ""}`.trim()}
        aria-hidden={!expanded}
        inert={!expanded ? true : undefined}
      >
        <div className="expandable-card-inner">{children}</div>
      </div>
    </section>
  );
}
