import { Suspense } from "react";
import type { ReactNode } from "react";
import { ErrorBoundary } from "./ErrorBoundary";

export function AsyncPanel({
  children,
  label,
  resetKey,
}: {
  children: ReactNode;
  label: string;
  resetKey?: unknown;
}) {
  return (
    <ErrorBoundary label={label} resetKey={resetKey}>
      <Suspense fallback={<p className="panel-loading" role="status">正在载入{label}…</p>}>
        {children}
      </Suspense>
    </ErrorBoundary>
  );
}
