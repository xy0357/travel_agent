import {
  Check,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Compass,
  MessageCircle,
  Plus,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type { WorkbenchController } from "./useWorkbenchController";
import { sessionBadgeIcons, sessionBadgeIndex } from "./presentation";
import { displayTravelRequest } from "../../lib/origin";
import { formatSessionListTitle } from "../../lib/ui";
import { SkeletonCard } from "../../components/motion";

export function SessionSidebar({
  workbench,
}: {
  workbench: WorkbenchController;
}) {
  const {
    payload,
    inspectorOpen,
    setInspectorOpen,
    modelLabel,
    modelsError,
    isLive,
    isOffline,
    liveSessions,
    historyLoading,
    historyError,
    historyCollapsed,
    setHistoryCollapsed,
    historyClearConfirm,
    setHistoryClearConfirm,
    historyMutation,
    historyMutationError,
    setHistoryMutationError,
    historyNotice,
    historyUndoToken,
    historyClearButtonRef,
    historyUndoButtonRef,
    sidebarOpen,
    setSidebarOpen,
    historySearch,
    setHistorySearch,
    sidebarRef,
    isEmpty,
    visibleSessions,
    formatSessionTime,
    refreshLiveHistory,
    clearRecentHistory,
    restoreRecentHistory,
    loadLiveSession,
    toggleLiveMode,
    newSession,
    openItinerary,
  } = workbench;
  const isDrawer = (isEmpty || !inspectorOpen) && sidebarOpen;
  return (
    <aside
      ref={sidebarRef}
      id="session-navigation"
      className={`sidebar ${sidebarOpen ? "is-open" : ""}`}
      aria-label="会话列表"
      role={isDrawer ? "dialog" : undefined}
      aria-modal={isDrawer ? true : undefined}
    >
      <div className="brand-lockup">
        <div className="brand-icon">
          <Compass size={25} strokeWidth={1.8} />
        </div>
        <div>
          <strong>旅程</strong>
          <span>把想法，变成旅程</span>
        </div>
        <button
          className="icon-button sidebar-close"
          onClick={() => setSidebarOpen(false)}
          aria-label="关闭历史导航"
        >
          <X size={18} />
        </button>
      </div>
      <button className="new-session" onClick={() => { setSidebarOpen(false); newSession(); }}>
        <Plus size={18} />
        <span>开启新旅程</span>
        <kbd>Alt+N</kbd>
      </button>
      <button
        className={`sidebar-current ${!inspectorOpen ? "is-current" : ""}`}
        onClick={() => { setSidebarOpen(false); setInspectorOpen(false); }}
        aria-pressed={!inspectorOpen}
      >
        <MessageCircle size={17} />
        <span>对话规划</span>
        <span className="nav-dot" />
      </button>
      {payload.itinerary && (
        <button
          className={`sidebar-current ${inspectorOpen ? "is-current" : ""}`}
          onClick={() => { setSidebarOpen(false); openItinerary(); }}
          aria-pressed={inspectorOpen}
        >
          <Compass size={17} />
          <span>旅行工作区</span>
          {payload.itinerary.unconfirmed.length > 0 && (
            <small>{payload.itinerary.unconfirmed.length} 项待确认</small>
          )}
        </button>
      )}
      <div
        className={`sidebar-section ${historyCollapsed ? "history-collapsed" : ""}`}
      >
        <div className="history-heading">
          <button
            className="sidebar-section-toggle"
            onClick={() => setHistoryCollapsed((value) => !value)}
            aria-expanded={!historyCollapsed}
          >
            <span className="sidebar-label">
              最近的旅行计划 <small>{liveSessions.length || ""}</small>
            </span>
            <ChevronDown size={15} />
          </button>
          <button
            ref={historyClearButtonRef}
            className="history-clear-button"
            disabled={
              !isLive ||
              isOffline ||
              historyLoading ||
              Boolean(historyMutation) ||
              liveSessions.length === 0
            }
            aria-label="隐藏最近对话"
            title={
              !isLive
                ? "切换到实时模式后隐藏"
                : isOffline
                  ? "离线模式下暂不可隐藏"
                  : "隐藏最近对话"
            }
            aria-expanded={historyClearConfirm}
            onClick={() => {
              setHistoryCollapsed(false);
              setHistoryClearConfirm(true);
              setHistoryMutationError(null);
            }}
          >
            <Trash2 size={15} />
          </button>
        </div>
        {historyClearConfirm && (
          <div
            className="history-clear-confirm"
            role="group"
            aria-label="确认隐藏最近对话"
          >
            <strong>隐藏最近对话？</strong>
            <p>
              仅隐藏最近列表，可撤销；源文件和记忆仍保留。正在规划的对话会保留。
            </p>
            <div>
              <button
                className="confirm-clear"
                disabled={Boolean(historyMutation)}
                onClick={() => void clearRecentHistory()}
              >
                {historyMutation === "clear" ? "正在隐藏…" : "确认隐藏"}
              </button>
              <button
                disabled={Boolean(historyMutation)}
                onClick={() => {
                  setHistoryClearConfirm(false);
                  setHistoryMutationError(null);
                  historyClearButtonRef.current?.focus();
                }}
              >
                取消
              </button>
            </div>
          </div>
        )}
        {historyNotice && (
          <div className="history-notice">
            <span role="status">{historyNotice}</span>
            {historyUndoToken && (
              <button
                ref={historyUndoButtonRef}
                onClick={() => void restoreRecentHistory()}
                disabled={!isLive || isOffline || Boolean(historyMutation)}
              >
                {historyMutation === "restore" ? "正在恢复…" : "撤销隐藏"}
              </button>
            )}
          </div>
        )}
        {historyMutationError && (
          <p className="history-mutation-error" role="alert">
            {historyMutationError}
          </p>
        )}
        {!historyCollapsed && (
          <>
            {liveSessions.length > 0 && (
              <label className="history-search">
                <Search size={14} />
                <input
                  type="search"
                  value={historySearch}
                  onChange={(event) => setHistorySearch(event.target.value)}
                  placeholder="搜索旅行计划"
                  aria-label="搜索历史会话"
                />
              </label>
            )}
            {historyLoading && (
              <div
                className="history-skeleton"
                role="status"
                aria-label="正在读取历史会话"
              >
                <SkeletonCard lines={2} />
                <SkeletonCard lines={2} />
                <SkeletonCard lines={2} />
              </div>
            )}
            {!historyLoading && liveSessions.length === 0 && (
              <div className="history-empty">
                <MessageCircle size={23} strokeWidth={1.5} />
                <p>
                  {historyError
                    ? "暂时无法读取历史"
                    : "每一段旅程，都从这里开始"}
                </p>
                <span>
                  {historyError
                    ? "检查后端服务后，再试一次。"
                    : "你的旅行计划会保存在这里，随时回来接着聊。"}
                </span>
                {historyError && (
                  <button onClick={() => void refreshLiveHistory()}>
                    重新加载
                  </button>
                )}
              </div>
            )}
            {!historyLoading &&
              liveSessions.length > 0 &&
              visibleSessions.length === 0 && (
                <div className="history-empty">
                  <p>没有找到相关计划</p>
                  <button onClick={() => setHistorySearch("")}>清除搜索</button>
                </div>
              )}
            <div className="session-list">
              {visibleSessions.map((session) => {
                const selected = payload.session.id === session.session_id;
                const rawTitle = displayTravelRequest(session.title?.trim() ?? "");
                const label = formatSessionListTitle(session, rawTitle);
                const badgeIndex = sessionBadgeIndex(session.session_id);
                const SessionIcon =
                  sessionBadgeIcons[badgeIndex % sessionBadgeIcons.length];
                const isIncomplete =
                  (session.latest_status === "submitted" ||
                    session.latest_status === "finished") &&
                  (session.latest_verification_status ===
                    "evidence_unverified" ||
                    session.latest_verification_status ===
                      "source_unavailable");
                return (
                  <button
                    className={`session-item ${selected ? "selected" : ""}`}
                    key={session.session_id}
                    onClick={() => {
                      setSidebarOpen(false);
                      void loadLiveSession(session);
                    }}
                    disabled={
                      isOffline ||
                      !session.latest_run_id ||
                      historyLoading ||
                      Boolean(historyMutation)
                    }
                    aria-current={selected ? "page" : undefined}
                    title={
                      session.latest_run_id
                        ? rawTitle || label
                        : "该会话暂无可加载运行"
                    }
                  >
                    <span
                      className={`session-status session-badge badge-${badgeIndex} ${selected ? "" : "session-status-muted"}`}
                    >
                      {selected ? (
                        <Check size={12} />
                      ) : (
                        <SessionIcon size={13} />
                      )}
                    </span>
                    <span className="session-copy">
                      <strong>{label}</strong>
                      <span className="session-meta-row">
                        <small>{formatSessionTime(session.updated_at)}</small>
                        {typeof session.run_count === "number" && session.run_count > 0 && (
                          <span className="session-turns-pill">{session.run_count} 轮</span>
                        )}
                        {session.latest_status && (
                          <span
                            className={`session-status-pill ${isIncomplete ? "status-incomplete" : `status-${session.latest_status}`}`}
                          >
                            {isIncomplete
                              ? "待补全"
                              : session.latest_status === "submitted" ||
                                  session.latest_status === "finished"
                                ? "已完成"
                                : [
                                      "running",
                                      "queued",
                                      "cancelling",
                                      "waiting_approval",
                                    ].includes(session.latest_status)
                                  ? "规划中"
                                  : session.latest_status === "cancelled"
                                    ? "已取消"
                                    : "需重试"}
                          </span>
                        )}
                      </span>
                    </span>
                    <ChevronRight size={14} className="session-more" />
                  </button>
                );
              })}
            </div>
          </>
        )}
      </div>
      <div className="sidebar-bottom">
        <div className="connection">
          <span
            className={`live-dot ${modelsError && isLive ? "is-offline" : ""}`}
          />
          <span>
            {isLive
              ? modelsError
                ? "服务暂时不可用"
                : "实时规划模式"
              : "本地回放模式"}
          </span>
          <button
            className="mini-toggle"
            onClick={toggleLiveMode}
            aria-label={isLive ? "切换到回放模式" : "切换到实时 API 模式"}
            title={isLive ? "切换到回放模式" : "切换到实时 API 模式"}
          >
            {isLive ? "LIVE" : "REPLAY"}
          </button>
        </div>
        <div className="model-row">
          <Sparkles size={14} />
          <span>{modelsError && isLive ? "请检查后端服务" : modelLabel}</span>
          <span
            title="模型与上下文由后端管理"
            aria-label="模型与上下文由后端管理"
          >
            <CircleHelp size={14} />
          </span>
        </div>
      </div>
    </aside>
  );
}
