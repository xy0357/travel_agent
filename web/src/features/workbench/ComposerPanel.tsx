import { MessageCircle, Route, SlidersHorizontal, Square } from "lucide-react";
import { TripComposer } from "../../components/TripComposer";
import { resolveOrigin } from "../../lib/origin";
import type { WorkbenchController } from "./useWorkbenchController";
import { TripPlanForm } from "./TripPlanForm";
import { SmartPopover } from "../../components/motion";

export function ComposerPanel({
  workbench,
}: {
  workbench: WorkbenchController;
}) {
  const {
    setActiveDialog,
    draft,
    setDraft,
    replyTarget,
    setReplyTarget,
    origin,
    modelLabel,
    modelProfile,
    models,
    modelsError,
    isLive,
    isOffline,
    isSending,
    activeRunId,
    viewedRunId,
    payload,
    composerRef,
    followMessages,
    isEmpty,
    tokenUsage,
    refreshModels,
    sendMessage,
    cancelRun,
    insertMention,
    canSend,
    canStartRun,
    composerMode,
    setComposerMode,
    tripPlanDraft,
    setTripPlanDraft,
    skipMemory,
    setSkipMemory,
    deepResearch,
    setDeepResearch,
    quickEditItinerary,
    addWishlistItem,
    itineraryReadOnly,
  } = workbench;
  const settings = (
    <button type="button" className="composer-settings" onClick={() => setActiveDialog("settings")} aria-haspopup="dialog">
      <SlidersHorizontal size={16} />
      <span>
        规划设置{resolveOrigin(origin) ? ` · ${resolveOrigin(origin)?.city.name}` : ""}
        {isLive ? ` · ${models.find(option => option.id === modelProfile)?.label ?? modelLabel}` : ""}
      </span>
    </button>
  );
  const isUnconfiguredModel =
    isLive &&
    models.length > 0 &&
    !models.find((option) => option.id === modelProfile)?.configured;
  const context = tokenUsage.context;
  const formatPercent = (value: number) => `${value.toLocaleString("zh-CN", { maximumFractionDigits: 1 })}%`;
  return (
    <div className="composer-wrap">
      <div className="composer-modes" role="group" aria-label="旅行输入方式">
        <button type="button" aria-pressed={composerMode === "question"} onClick={() => setComposerMode("question")}><MessageCircle size={16} aria-hidden="true" />问一问</button>
        <button type="button" aria-pressed={composerMode === "plan"} onClick={() => setComposerMode("plan")}><Route size={16} aria-hidden="true" />规划行程</button>
      </div>
      {composerMode === "plan" ? (
        isSending ? (
          <div className="composer-toolbar trip-plan-running">
            <span>正在规划行程</span>
            <button type="button" className="stop-button" onClick={() => void cancelRun()}><Square size={14} fill="currentColor" />停止规划</button>
          </div>
        ) : (
          <TripPlanForm
            draft={tripPlanDraft}
            onDraftChange={setTripPlanDraft}
            canSubmit={canStartRun}
            onPlan={(request) => {
              followMessages.current = true;
              void sendMessage(request);
            }}
          >
            {settings}
          </TripPlanForm>
        )
      ) : <TripComposer
        value={draft}
        onChange={setDraft}
        onSend={() => {
          followMessages.current = true;
          void sendMessage();
        }}
        onStop={() => void cancelRun()}
        busy={isSending}
        canSend={canSend}
        firstMessage={isEmpty}
        inputRef={composerRef}
        replyTarget={replyTarget}
        onClearReply={() => setReplyTarget(null)}
        onInsertMention={insertMention}
        skipMemory={skipMemory}
        onToggleSkipMemory={setSkipMemory}
        deepResearch={deepResearch}
        onToggleDeepResearch={setDeepResearch}
        onImportBooking={
          itineraryReadOnly
            ? undefined
            : !isEmpty
              ? (raw) => {
                  followMessages.current = true;
                  void quickEditItinerary(`@本地模型 锁定已订：${raw}`);
                }
              : (raw) => {
                  setDraft(draft ? `${draft}\n锁定已订：${raw}` : `锁定已订：${raw}`);
                }
        }
        onSendPrompt={(prompt) => {
          followMessages.current = true;
          void sendMessage(prompt);
        }}
        onAddWishlist={itineraryReadOnly ? undefined : (item) => void addWishlistItem(item)}
        isOffline={isOffline}
        sessionId={payload.session.id}
        runId={viewedRunId ?? activeRunId ?? undefined}
        itineraryRunId={itineraryReadOnly ? undefined : payload.itineraryRunId ?? undefined}
        destination={payload.itinerary?.destination || tripPlanDraft.destination || ""}
        daysCount={payload.itinerary?.days.length}
        modelProfile={modelProfile}
      >
        {settings}
      </TripComposer>}
      <div className="composer-footer">
        <span
          id="composer-guidance"
          className={
            isLive && modelsError
              ? "composer-error"
              : isUnconfiguredModel
                ? "composer-warning"
                : ""
          }
        >
          {isLive && modelsError ? (
            <>
              无法读取模型，请检查后端服务。
              <button type="button" onClick={refreshModels}>重试</button>
            </>
          ) : isLive && models.length === 0 ? (
            "正在载入模型…"
          ) : isUnconfiguredModel ? (
            <>
              所选模型未配置，请在设置中填写 URL 与 API Key。
              <button type="button" onClick={() => setActiveDialog("settings")}>去配置</button>
            </>
          ) : composerMode === "question" ? (
            "Enter 发送，Shift + Enter 换行"
          ) : "添加途经点，串起想去的地方"}
        </span>
        <SmartPopover
          preferred="top"
          ariaLabel="上下文与缓存统计"
          trigger={({ toggle }) => (
            <button type="button" className="usage-caption-trigger" onClick={toggle}>
              上下文 {context ? `约 ${formatPercent(100 * context.tokens / context.budget)}` : "—"}
              {" · "}缓存 {tokenUsage.cacheRate === undefined ? "—" : formatPercent(tokenUsage.cacheRate)}
            </button>
          )}
        >
          <div className="usage-details" style={{ fontSize: "0.78rem", color: "#4b576d", lineHeight: 1.65 }}>
            {context
              ? `最近一次组装约 ${context.tokens.toLocaleString()} / ${context.budget.toLocaleString()} tokens`
              : "等待上下文统计"}
            <br />
            输入 {tokenUsage.prompt.toLocaleString()} · 输出 {tokenUsage.completion.toLocaleString()}
            <br />
            {tokenUsage.cacheRate === undefined ? "缓存统计由模型提供，目前无完整数据。" : "缓存利用率为本次运行中缓存命中的输入 tokens 占比。"}
          </div>
        </SmartPopover>
      </div>
    </div>
  );
}
