import { lazy, Suspense, useEffect, useState } from "react";
import { Bookmark, Compass, Map, Plus, Settings, SlidersHorizontal, Sparkles, Undo2 } from "lucide-react";
import { useWorkbenchController } from "./features/workbench/useWorkbenchController";
import { SessionSidebar } from "./features/workbench/SessionSidebar";
import { ComposerPanel } from "./features/workbench/ComposerPanel";
import { ConversationHeader } from "./features/workbench/ConversationHeader";
import { ConversationContent } from "./features/workbench/ConversationContent";
import { ItineraryPanel } from "./features/workbench/ItineraryPanel";
import { GroupActivitySidebar } from "./components/GroupActivitySidebar";
import { MemberMessagesDialog } from "./components/MemberMessagesDialog";
import { WishlistPanel } from "./components/WishlistPanel";
import { WorkbenchDialog } from "./components/WorkbenchDialog";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { CommandPalette, MagnifyingDock, ResizableSplit, ToastStack, type CommandEntry, type DockActionItem } from "./components/motion";
import { adoptPromptForHighlight, deriveGuideHighlights } from "./lib/groupChat";
import type { BotRosterEntry } from "./lib/groupChat";
import { pushToast } from "./lib/motionPrimitives";

const SettingsDialog = lazy(() =>
  import("./features/workbench/SettingsDialog").then((m) => ({ default: m.SettingsDialog })),
);
const ItineraryCompareDialog = lazy(() =>
  import("./components/ItineraryCompareDialog").then((m) => ({ default: m.ItineraryCompareDialog })),
);

export default function App() {
  const workbench = useWorkbenchController();
  const {
    payload,
    inspectorOpen,
    dockOpen,
    setDockOpen,
    dockTab,
    setDockTab,
    pendingSections,
    isSending,
    itineraryReadOnly,
    streamingThinking,
    streamingAnswer,
    runProgress,
    elapsedMs,
    activeDialog,
    setActiveDialog,
    commandOpen,
    setCommandOpen,
    newSession,
    liveSessions,
    loadLiveSession,
    undoRunChange,
    sidebarOpen,
    setSidebarOpen,
    isEmpty,
    runGeneration,
    activeRunId,
    viewedRunId,
    adoptToolCard,
    pendingAdoptKeys,
    quickEditItinerary,
    replanDayFromNow,
    openItinerary,
    insertMention,
    locateChatEvidence,
    wishlist,
    wishlistNames,
    addWishlistItem,
    removeWishlistItem,
    removeWishlistItems,
  } = workbench;
  const [inspectedMember, setInspectedMember] = useState<BotRosterEntry | null>(null);
  useEffect(() => {
    if (isEmpty) {
      setInspectedMember(null);
    }
  }, [isEmpty]);
  const composer = <ComposerPanel workbench={workbench} />;
  const mapGeneration = runGeneration.current;
  const showDock = !isEmpty && !inspectorOpen && dockOpen;
  const isConversationView = !isEmpty && !inspectorOpen;
  const guideHighlights = deriveGuideHighlights(payload.events);
  const dockItems: DockActionItem[] = [
    {
      id: "new",
      label: "开启新旅程",
      icon: <Plus size={17} />,
      onClick: () => {
        if (isEmpty) {
          pushToast({ title: "已在新建旅程页面，可直接输入出发地与目的地", tone: "info" });
        } else {
          newSession();
        }
        window.requestAnimationFrame(() => workbench.composerRef.current?.focus());
      },
    },
    {
      id: "itinerary",
      label: "行程详情",
      icon: <Map size={17} />,
      active: inspectorOpen,
      onClick: () => {
        if (payload.itinerary) {
          openItinerary("overview");
          return;
        }
        if (liveSessions.length > 0) {
          setSidebarOpen(true);
          pushToast({ title: "当前尚未生成行程，请在左侧选择已有旅程或先发起规划", tone: "info" });
        } else {
          window.requestAnimationFrame(() => workbench.composerRef.current?.focus());
          pushToast({ title: "尚未生成行程，请先输入旅行需求并开始规划", tone: "info" });
        }
      },
    },
    {
      id: "wishlist",
      label: "候选池",
      icon: <Bookmark size={17} />,
      active: (showDock && dockTab === "wishlist") || activeDialog === "wishlist",
      badge: wishlist.length > 0 ? wishlist.length : undefined,
      onClick: () => {
        if (isEmpty) {
          setActiveDialog("wishlist");
          return;
        }
        workbench.setInspectorOpen(false);
        setDockOpen(true);
        setDockTab("wishlist");
      },
    },
    {
      id: "ideas",
      label: "目的地灵感",
      icon: <Compass size={17} />,
      onClick: () => setActiveDialog("destinations"),
    },
    {
      id: "command",
      label: "命令面板 (⌘K)",
      icon: <Sparkles size={17} />,
      active: commandOpen,
      onClick: () => setCommandOpen(true),
    },
  ];
  const commandItems: CommandEntry[] = [
    {
      id: "new-session",
      label: "开启新旅程",
      group: "核心操作",
      keywords: "new reset 清空 新建 对话",
      shortcut: "Alt+N",
      icon: <Plus size={14} />,
      onSelect: () => {
        newSession();
        window.requestAnimationFrame(() => workbench.composerRef.current?.focus());
      },
    },
    {
      id: "open-settings",
      label: "打开规划设置",
      group: "核心操作",
      keywords: "settings model origin offline 模型 出发地 离线",
      icon: <Settings size={14} />,
      onSelect: () => setActiveDialog("settings"),
    },
    {
      id: "open-destinations",
      label: "浏览目的地灵感库",
      group: "核心操作",
      keywords: "ideas explore 灵感 目的地",
      icon: <Compass size={14} />,
      onSelect: () => setActiveDialog("destinations"),
    },
    ...(payload.itinerary
      ? [
          {
            id: "open-inspector",
            label: "打开完整行程看板",
            group: "核心操作",
            keywords: "itinerary map budget 详情 地图 预算",
            icon: <Map size={14} />,
            onSelect: () => openItinerary("overview"),
          },
          {
            id: "open-compare",
            label: "开启方案对比视图",
            group: "核心操作",
            keywords: "compare diff 对比 备选",
            icon: <SlidersHorizontal size={14} />,
            onSelect: () => setActiveDialog("compare"),
          },
        ]
      : []),
    ...(workbench.isLive && !itineraryReadOnly && payload.itineraryRunId
      ? [
          {
            id: "undo-run",
            label: "撤销最近一次行程改动",
            group: "核心操作",
            keywords: "undo rollback 撤销 恢复",
            icon: <Undo2 size={14} />,
            onSelect: () => void undoRunChange(),
          },
        ]
      : []),
    ...(["@本地模型", "@气象", "@12306", "@飞猪", "@攻略", "@小红书", "@点点", "@高德"] as const).map((mention) => ({
      id: `mention-${mention}`,
      label: `呼出 ${mention}`,
      group: "呼出助手",
      keywords: `mention @ ${mention}`,
      onSelect: () => {
        insertMention(mention);
        window.requestAnimationFrame(() => workbench.composerRef.current?.focus());
      },
    })),
    ...liveSessions.slice(0, 5).map((session) => ({
      id: `session-${session.session_id}`,
      label: session.title || "未命名旅程",
      group: "最近旅程",
      keywords: `${session.destination || ""} ${session.title || ""}`,
      onSelect: () => void loadLiveSession(session),
    })),
  ];
  return (
    <div className={`app-shell ${isEmpty ? "is-start-page" : ""} ${isConversationView ? "is-conversation-view" : ""}`.trim()}>
      <div className={`workspace ${inspectorOpen ? "has-inspector" : ""}`}>
        {sidebarOpen && (
          <button
            className={`sidebar-backdrop ${isEmpty ? "is-start-backdrop" : "is-mobile-backdrop"}`}
            onClick={() => setSidebarOpen(false)}
            aria-label="收起历史抽屉遮罩"
          />
        )}
        <SessionSidebar workbench={workbench} />
        <main
          className={`conversation ${isEmpty ? "is-empty" : ""}`}
          aria-label="对话与运行轨迹"
          inert={isEmpty && sidebarOpen ? true : undefined}
        >
          <ConversationHeader workbench={workbench} />
          {showDock ? (
            <div className="conversation-split">
              <div className="conversation-chat-column">
                <ConversationContent workbench={workbench} composer={composer} />
                {composer}
              </div>
              <ResizableSplit />
              <GroupActivitySidebar
                activeTab={dockTab}
                onSelectTab={setDockTab}
                itinerary={payload.itinerary}
                events={payload.events}
                runProgress={runProgress}
                streamingThinking={streamingThinking}
                streamingAnswer={streamingAnswer}
                elapsedMs={elapsedMs}
                isSending={isSending}
                pendingSections={pendingSections}
                backgroundEnrichment={workbench.backgroundEnrichment}
                runId={itineraryReadOnly ? null : payload.itineraryRunId}
                runStatus={payload.itineraryStatus ?? workbench.runStatus}
                guideHighlights={guideHighlights}
                wishlist={wishlist}
                wishlistNames={wishlistNames}
                onAddWishlistItem={itineraryReadOnly ? undefined : addWishlistItem}
                onRemoveWishlistItem={itineraryReadOnly ? undefined : removeWishlistItem}
                onRemoveWishlistItems={itineraryReadOnly ? undefined : removeWishlistItems}
                readOnly={itineraryReadOnly}
                onMention={insertMention}
                onLocateEvidence={locateChatEvidence}
                onQuickEdit={itineraryReadOnly ? undefined : (prompt) => void quickEditItinerary(prompt)}
                onReplanFromNow={itineraryReadOnly ? undefined : (input) => void replanDayFromNow(input)}
                onInspectMember={(member) => {
                  if (member.id !== "model" && member.name !== "本地模型") {
                    setInspectedMember(member);
                  }
                }}
                onOpenInspector={(tab, options) => openItinerary(tab, options)}
                onAdoptHighlight={
                  itineraryReadOnly
                    ? undefined
                    : (highlight) =>
                        void adoptToolCard(
                          {
                            callId: highlight.callId,
                            persona: highlight.persona,
                            cardType: highlight.persona === "小红书" ? "rednote" : "diandian",
                            itemLabel: highlight.adoptLabel || highlight.title,
                            summary: `${highlight.persona} · ${highlight.title}`.slice(0, 300),
                          },
                          adoptPromptForHighlight(highlight),
                        )
                }
                pendingAdoptKeys={new Set(pendingAdoptKeys)}
                onHide={() => setDockOpen(false)}
              />
            </div>
          ) : (
            <>
              <ConversationContent workbench={workbench} composer={composer} />
              {!isEmpty && composer}
            </>
          )}
        </main>
        {inspectorOpen && (
          <ItineraryPanel workbench={workbench} generation={mapGeneration} />
        )}
        {(activeDialog === "settings" || activeDialog === "destinations") && (
          <ErrorBoundary
            label={activeDialog === "settings" ? "规划设置" : "目的地灵感"}
            resetKey={activeDialog}
            onReset={() => setActiveDialog(null)}
          >
            <Suspense fallback={null}>
              <SettingsDialog workbench={workbench} />
            </Suspense>
          </ErrorBoundary>
        )}
        {activeDialog === "compare" && payload.itinerary && (
          <ErrorBoundary
            label="方案对比"
            resetKey={`${activeDialog}-${viewedRunId ?? activeRunId ?? ""}`}
            onReset={() => setActiveDialog(null)}
          >
            <Suspense fallback={null}>
              <ItineraryCompareDialog
                currentItinerary={payload.itinerary}
                currentRunId={payload.itineraryRunId ?? null}
                isOffline={workbench.isOffline}
                onClose={() => setActiveDialog(null)}
                onGenerateAlternative={itineraryReadOnly ? undefined : () =>
                  void quickEditItinerary(
                    "@本地模型 保持当前出发地、日期与已锁班次，基于当前方案给出一版更轻松且室内优先的备选对比方案",
                  )
                }
              />
            </Suspense>
          </ErrorBoundary>
        )}
        {activeDialog === "wishlist" && (
          <WorkbenchDialog title="行程候选池" onClose={() => setActiveDialog(null)}>
            <WishlistPanel
              wishlist={wishlist}
              itinerary={payload.itinerary}
              isUpdating={isSending}
              readOnly={itineraryReadOnly}
              onAddWishlistItem={addWishlistItem}
              onRemoveWishlistItem={removeWishlistItem}
              onRemoveWishlistItems={removeWishlistItems}
              onQuickEdit={
                itineraryReadOnly
                  ? undefined
                  : (prompt) => {
                      setActiveDialog(null);
                      void quickEditItinerary(prompt);
                    }
              }
            />
          </WorkbenchDialog>
        )}
        {inspectedMember && (
          <MemberMessagesDialog
            member={inspectedMember}
            events={payload.events}
            itinerary={payload.itinerary}
            runId={viewedRunId ?? activeRunId}
            itineraryRunId={itineraryReadOnly ? null : payload.itineraryRunId}
            isOffline={workbench.isOffline}
            wishlistNames={wishlistNames}
            onClose={() => setInspectedMember(null)}
            onMention={(mention) => {
              insertMention(mention);
              window.requestAnimationFrame(() => workbench.composerRef.current?.focus());
            }}
            onReply={(ref) => {
              workbench.setReplyTarget(ref);
              window.requestAnimationFrame(() => workbench.composerRef.current?.focus());
            }}
            onAdopt={itineraryReadOnly ? undefined : (ref, prompt) => void adoptToolCard(ref, prompt)}
            pendingAdoptKeys={new Set(pendingAdoptKeys)}
            isFirstRunRunning={isSending && !payload.itinerary}
            onAddToWishlist={itineraryReadOnly ? undefined : addWishlistItem}
            onRetryEnrichment={
              !workbench.isOffline && !itineraryReadOnly
                ? (persona, targetRunId) => void workbench.retryBackgroundEnrichment(persona, targetRunId)
                : undefined
            }
          />
        )}
      </div>
      <MagnifyingDock
        items={dockItems}
        placement={!isEmpty ? "chat-corner" : "center"}
        defaultCollapsed={!isEmpty}
      />
      <CommandPalette
        open={commandOpen}
        items={commandItems}
        onClose={() => setCommandOpen(false)}
      />
      <ToastStack />
    </div>
  );
}
