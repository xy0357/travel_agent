import { Component } from "react";
import type { ErrorInfo, ReactNode } from "react";

interface ErrorBoundaryProps {
  children: ReactNode;
  label?: string;
  resetKey?: unknown;
  onReset?: () => void;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

/** Catch lazy chunk-load or rendering failures so offline/transient faults degrade cleanly. */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false });
    }
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) {
    // Failure is surfaced inline via the recovery UI without crashing the shell.
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="panel-error" role="alert">
          <p>
            {this.props.label ? `${this.props.label}暂时无法显示` : "此区域暂时无法显示"}
            （可能处于离线状态或资源加载失败），已保存的行程仍然保留。
          </p>
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", marginTop: "8px" }}>
            <button
              type="button"
              onClick={() => {
                this.setState({ hasError: false });
                this.props.onReset?.();
              }}
            >
              重试加载
            </button>
            <button type="button" onClick={() => window.location.reload()}>
              重新载入页面
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
