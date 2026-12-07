import { useEffect, useState } from "react";
import { ArrowUpRight, Compass, Menu, PanelRight, PanelRightOpen, Plus, RotateCcw, Scale, Search, SlidersHorizontal, Users } from "lucide-react";
import { deriveActiveWorker } from "../../lib/groupChat";
import { MagneticButton, SmartPopover } from "../../components/motion";
import type { WorkbenchController } from "./useWorkbenchController";

export function ConversationHeader({
  workbench,
}: {
  workbench: WorkbenchController;
}) {
  const {
    payload,
    inspectorOpen,
    setInspectorOpen,
    setActiveDialog,
    runStatus,
    isLive,
    isSending,
    activeRunId,
    viewedRunId,
    runProgress,
    streamingThinking,
    streamingAnswer,
    elapsedMs,
    backgroundEnrichment,
    dockOpen,
    setDockOpen,
    sidebarOpen,
    setSidebarOpen,
    composerRef,
    isEmpty,
    newSession,
    replayCurrentRun,
    openItinerary,
    loadOfflineTrip,
    isOffline,
    offlineTrips,
    installPromptEvent,
    setInstallPromptEvent,
    portableMode,
    setCommandOpen,
  } = workbench;
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    if (!isEmpty) {
      setScrolled(false);
      return;
    }
    const onScroll = () => setScrolled(window.scrollY > 18);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, [isEmpty]);
  const bgBusy = !isSending && backgroundEnrichment?.status === "running";
  const activeWorker = deriveActiveWorker({
    events: payload.events,
    runProgress,
    streamingThinking,
    streamingAnswer,
    isSending,
    elapsedMs,
    backgroundEnrichment,
  });
  const focusComposer = () => {
    const input = composerRef.current ?? document.querySelector<HTMLInputElement>(".trip-plan input[name=origin]");
    input?.focus();
  };
  const startingModel = payload.events.find(event => event.kind === "run_start" && event.model)?.model;
  const fallbackModel = payload.events.find(event => event.kind === "model_fallback" && event.model)?.model;
  const assessment = payload.events.filter(event => event.kind === "output_validated").slice(-1)[0]?.assessment;
  const experienceLabel = assessment?.experience === "complete" ? "安排完整"
    : assessment?.experience === "attention" ? "有优化建议"
      : assessment?.experience === "needs_revision" ? "需完善安排" : "尚未评估";
  return isEmpty ? (
    <header className={`catalog-masthead ${scrolled ? "is-scrolled" : ""}`.trim()}>
      <div className="catalog-masthead-inner">
        <button
          className="catalog-wordmark"
          onClick={focusComposer}
          aria-label="旅程，开始规划"
        >
          <Compass className="catalog-brand-icon" size={29} strokeWidth={1.5} aria-hidden="true" />
          旅程
        </button>
        <nav aria-label="旅行导航">
          <button onClick={() => setActiveDialog("destinations")} aria-haspopup="dialog">
            目的地灵感
          </button>
          <button
            onClick={() => setSidebarOpen(true)}
            aria-label="打开历史导航"
            aria-expanded={sidebarOpen}
            aria-controls="session-navigation"
          >
            我的旅程
          </button>
          <button
            onClick={() => setActiveDialog("settings")}
            aria-haspopup="dialog"
          >
            设置
          </button>
        </nav>
        <div className="catalog-masthead-actions">
          <button
            type="button"
            className="catalog-cmd-btn"
            onClick={() => setCommandOpen(true)}
            aria-label="打开全局命令面板 (Ctrl+K)"
            title="命令面板 (Ctrl+K)"
          >
            <Search size={14} aria-hidden="true" />
            <span>⌘K</span>
          </button>
          <MagneticButton className="catalog-nav-primary" maxShift={3} onClick={focusComposer}>
            开始规划<ArrowUpRight size={15} aria-hidden="true" />
          </MagneticButton>
        </div>
      </div>
    </header>
  ) : (
    <header className="conversation-header">
      <button
        type="button"
        className="icon-button mobile-sidebar-trigger"
        onClick={() => setSidebarOpen(true)}
        aria-label="打开历史导航"
        aria-expanded={sidebarOpen}
        aria-controls="session-navigation"
        title="历史旅程与新建"
      >
        <Menu size={18} />
      </button>
      <div className="conversation-title">
        <h1>{isEmpty ? "旅行规划" : payload.session.title}</h1>
        <SmartPopover
          preferred="bottom"
          ariaLabel="运行状态与更多操作"
          trigger={({ toggle }) => {
            const busy = isSending || bgBusy;
            const statusText = isSending && activeWorker
              ? `${activeWorker.persona} 工作中`
              : bgBusy && activeWorker
                ? backgroundEnrichment.streamConnected === false
                  ? "后台攻略连接中断，正在同步"
                  : `${activeWorker.persona} 后台补充中`
                : isSending && runProgress?.phase === "itinerary"
                  ? "整理行程中"
                  : runStatus === "timeout"
                    ? "已超时"
                    : runStatus === "failed"
                      ? "规划失败"
                      : runStatus === "cancelled"
                        ? "已停止"
                        : runStatus === "budget"
                          ? "预算中断"
                          : runStatus === "stopped"
                            ? "规划中断"
                            : runStatus === "submitted" && assessment?.experience === "needs_revision"
                              ? "行程草稿 · 安排待完善"
                              : runStatus === "submitted" && payload.itinerary?.unconfirmed.length
                                ? "行程已生成 · 资料待补全"
                                : payload.itinerary
                                  ? "行程已就绪"
                                  : "7 位助手协同";
            return (
              <button
                type="button"
                className={`apple-status-pill status-${runStatus} ${busy ? "is-busy" : ""}`.trim()}
                onClick={toggle}
                title="查看运行状态与更多操作"
              >
                <span className={`apple-status-dot ${busy ? "is-busy" : payload.itinerary ? "is-ready" : ""}`.trim()} aria-hidden="true" />
                <span>{statusText}</span>
              </button>
            );
          }}
        >
          <div className="apple-popover-menu">
            <div className="apple-popover-meta">
              <div><strong>当前模型</strong><span>{fallbackModel || startingModel || workbench.modelLabel}</span></div>
              <div><strong>证据核验</strong><span>{assessment?.evidence === "passed" ? "校验通过" : assessment ? "待补全" : "尚未评估"}</span></div>
              <div><strong>行程体验</strong><span>{experienceLabel}</span></div>
              <div><strong>离线缓存</strong><span>{offlineTrips.length} / 3 份</span></div>
            </div>
            <div className="apple-popover-divider" role="separator" />
            <div className="apple-popover-actions">
              <button type="button" className="apple-popover-action" onClick={() => newSession()}>
                <Plus size={14} />
                <span>开启新旅程</span>
              </button>
              {payload.itinerary && (
                <button
                  type="button"
                  className={`apple-popover-action ${inspectorOpen && portableMode ? "is-active" : ""}`.trim()}
                  onClick={() => openItinerary("days", { portable: true })}
                >
                  <Users size={14} />
                  <span>便携伴游与问路卡</span>
                </button>
              )}
              {payload.itinerary && (
                <button type="button" className="apple-popover-action" onClick={() => setActiveDialog("compare")}>
                  <Scale size={14} />
                  <span>A / B 方案对比</span>
                </button>
              )}
              {(viewedRunId || activeRunId) && (
                <button
                  type="button"
                  className="apple-popover-action"
                  disabled={isSending || isOffline}
                  title={isOffline ? "离线模式下暂不支持重放运行" : undefined}
                  onClick={() => void replayCurrentRun()}
                >
                  <RotateCcw size={14} />
                  <span>{isLive ? "重放当前运行" : "重置回放"}</span>
                </button>
              )}
              {installPromptEvent && (
                <button
                  type="button"
                  className="apple-popover-action"
                  onClick={() => {
                    void installPromptEvent.prompt().finally(() => setInstallPromptEvent(null));
                  }}
                >
                  <Compass size={14} />
                  <span>安装为桌面应用</span>
                </button>
              )}
            </div>
          </div>
        </SmartPopover>
      </div>
      <div className="conversation-actions">
        <button
          type="button"
          className="icon-button command-header-trigger"
          onClick={() => setCommandOpen(true)}
          title="命令面板 (Ctrl+K)"
          aria-label="打开命令面板"
        >
          <Search size={16} />
        </button>
        <button
          type="button"
          className="icon-button settings-header-trigger"
          onClick={() => setActiveDialog("settings")}
          title="规划设置与运行状态"
          aria-label="规划设置"
          aria-haspopup="dialog"
        >
          <SlidersHorizontal size={17} />
        </button>
        {!inspectorOpen && (
          <button
            type="button"
            className={`icon-button dock-header-toggle ${dockOpen ? "active" : ""}`}
            onClick={() => setDockOpen((value) => !value)}
            title={dockOpen ? "收起协作侧栏" : "打开协作侧栏"}
            aria-label={dockOpen ? "收起协作侧栏" : "打开协作侧栏"}
            aria-expanded={dockOpen}
          >
            <PanelRightOpen size={17} />
          </button>
        )}
        <MagneticButton
          type="button"
          maxShift={3}
          className={`inspector-trigger ${inspectorOpen ? "active" : ""}`}
          onClick={() =>
            inspectorOpen ? setInspectorOpen(false) : openItinerary()
          }
          aria-expanded={inspectorOpen}
          aria-controls="itinerary-details"
          title="查看行程详情"
          aria-label="查看行程详情"
        >
          <PanelRight size={16} />
          <span>行程详情</span>
          {payload.itinerary && <span className="itinerary-ready-dot" />}
        </MagneticButton>
      </div>
      {isOffline && (
        <div className="offline-status-banner" role="status">
          <span>当前离线 · 已加载本地缓存路书（共 {offlineTrips.length} 份）</span>
          {offlineTrips.length > 0 && (
            <div className="offline-trip-pills">
              {offlineTrips.map((trip) => (
                <button
                  key={trip.id}
                  type="button"
                  onClick={() => loadOfflineTrip(trip.id, { portable: true })}
                >
                  {trip.destination}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </header>
  );
}
