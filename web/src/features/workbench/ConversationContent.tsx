import {
  AlertTriangle,
  CalendarDays,
  ChevronRight,
  FileCheck2,
  Download,
  MapPin,
  Printer,
  RotateCcw,
  Share2,
  WalletCards,
} from "lucide-react";
import { api } from "../../lib/api";
import { openItineraryPrintView } from "../../lib/printItinerary";
import { GroupChatFeed } from "../../components/GroupChatFeed";
import { formatCurrency } from "../../lib/format";
import { CatalogHome } from "../../components/CatalogHome";
import { ShareCardDialog } from "../../components/ShareCardDialog";
import { StatusPill } from "./presentation";
import type { WorkbenchController } from "./useWorkbenchController";
import { lazy, Suspense, useState, type ReactNode } from "react";
import { tripPlanIntro } from "../../lib/tripPlan";
import { pushToast } from "../../lib/motionPrimitives";
import { AnimatedCounter, MagneticButton, MorphDialog, SpotlightCard, TiltCard } from "../../components/motion";

const ItineraryMap = lazy(() => import("../../components/ItineraryMap").then(module => ({ default: module.ItineraryMap })));
export function ConversationContent({
  workbench,
  composer,
}: {
  workbench: WorkbenchController;
  composer: ReactNode;
}) {
  const {
    scenery,
    sceneryChanged,
    payload,
    streamingAnswer,
    streamingThinking,
    runStatus,
    modelProfile,
    models,
    isLive,
    isOffline,
    itineraryReadOnly,
    isSending,
    activeRunId,
    viewedRunId,
    historyMutation,
    destinationImage,
    setDestinationImage,
    destinationImageLabel,
    destinationImageCredit,
    runProgress,
    elapsedMs,
    sendError,
    messageScrollRef,
    followMessages,
    isEmpty,
    rotateScenery,
    isInternalPlannerMessage,
    sendMessage,
    adoptToolCard,
    pendingAdoptKeys,
    retryBackgroundEnrichment,
    selectIdea,
    openItinerary,
    replyToToolCard,
    locateTarget,
    locateChatEvidence,
    wishlistNames,
    addWishlistItem,
  } = workbench;
  const [shareOpen, setShareOpen] = useState(false);
  const [photoZoomOpen, setPhotoZoomOpen] = useState(false);
  const messages = payload.messages.filter(message => !isInternalPlannerMessage(message));
  const lastMessage = messages[messages.length - 1];
  const showLiveMap = isSending && lastMessage?.role === "user" && lastMessage.content.startsWith(tripPlanIntro);
  const preview = showLiveMap
    ? [...payload.events].reverse().find(event => event.mapPreview)?.mapPreview
    : undefined;
  const roundCount = Math.max(1, messages.filter((message) => message.role === "user").length);
  const scrollBody = (
    <div
      ref={messageScrollRef}
      className="message-scroll"
      onScroll={(event) => {
        const scroll = event.currentTarget;
        followMessages.current =
          scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 100;
      }}
    >
      {isEmpty && (
        <CatalogHome
          photos={scenery}
          composer={composer}
          onSelect={selectIdea}
          onRotate={rotateScenery}
          changed={sceneryChanged}
        />
      )}
      {destinationImage && (
        <>
          <TiltCard maxDeg={3.5} className="destination-photo-tilt">
            <section className="destination-photo" aria-label="目的地背景图片">
              <button
                type="button"
                className="destination-photo-trigger"
                aria-label="放大查看目的地图片"
                onClick={() => setPhotoZoomOpen(true)}
              >
                <img
                  src={destinationImage}
                  alt="目的地风景"
                  referrerPolicy="no-referrer"
                  onError={() => setDestinationImage(null)}
                />
                <span className="destination-photo-zoom-badge">点击放大</span>
              </button>
              <div className="destination-photo-caption">
                <span>目的地灵感</span>
                <small>
                  {destinationImageCredit ? (
                    <a
                      href={destinationImageCredit}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      {destinationImageLabel} · 来源
                    </a>
                  ) : (
                    destinationImageLabel
                  )}
                </small>
              </div>
            </section>
          </TiltCard>
          <MorphDialog
            open={photoZoomOpen}
            className="morph-photo-lightbox"
            maxWidth="820px"
            ariaLabel="目的地风景大图"
            title={destinationImageLabel || "目的地实拍"}
            onClose={() => setPhotoZoomOpen(false)}
          >
            <img src={destinationImage} alt="目的地风景大图" referrerPolicy="no-referrer" />
            {destinationImageCredit && (
              <div className="morph-dialog-footer">
                <a href={destinationImageCredit} target="_blank" rel="noopener noreferrer" style={{ color: "#2458d3", fontSize: "0.82rem" }}>
                  查看图片来源 ↗
                </a>
              </div>
            )}
          </MorphDialog>
        </>
      )}
      {!isEmpty && (
        <div className="message-list">
          <GroupChatFeed
            messages={messages}
            events={payload.events}
            itinerary={payload.itinerary}
            runId={viewedRunId ?? activeRunId ?? undefined}
            itineraryRunId={itineraryReadOnly ? undefined : payload.itineraryRunId ?? undefined}
            runStatus={runStatus}
            isOffline={isOffline}
            readOnly={itineraryReadOnly}
            isSending={isSending}
            streamingThinking={streamingThinking}
            streamingAnswer={streamingAnswer}
            runProgress={runProgress}
            elapsedMs={elapsedMs}
            locateTarget={locateTarget}
            onReply={replyToToolCard}
            onAdopt={itineraryReadOnly ? undefined : (ref, prompt) => void adoptToolCard(ref, prompt)}
            pendingAdoptKeys={new Set(pendingAdoptKeys)}
            wishlistNames={wishlistNames}
            onAddToWishlist={itineraryReadOnly ? undefined : (item) => void addWishlistItem(item)}
            onRetryEnrichment={
              !isOffline && !itineraryReadOnly
                ? (persona, targetRunId) => void retryBackgroundEnrichment(persona, targetRunId)
                : undefined
            }
            onLocateEvidence={locateChatEvidence}
            onOpenItinerary={() => openItinerary("overview")}
            onUndoRun={(targetRunId) => void workbench.undoRunChange(targetRunId)}
            undoRunId={itineraryReadOnly ? null : payload.itineraryRunId}
          />
          {showLiveMap && (
            <section className="trip-live-map" aria-label="实时规划地图">
              <h2>实时规划地图</h2>
              <p role="status">{preview?.mapPlaces?.length
                ? `已定位 ${preview.mapPlaces.length} 个地点，行程仍在核验。`
                : "正在规划路线，地点定位后会在地图上逐批显示。"}</p>
              {!!preview?.mapPlaces?.length && (
                <Suspense fallback={<p>正在载入地图…</p>}>
                  <ItineraryMap itinerary={preview} livePreview />
                </Suspense>
              )}
            </section>
          )}
          {sendError && (
            <p className="send-error" role="alert">
              <AlertTriangle size={16} />
              {sendError}
            </p>
          )}
          {isLive &&
            !isOffline &&
            !isSending &&
            viewedRunId &&
            ["failed", "timeout", "stopped"].includes(runStatus) && (
              <button
                className="trace-disclosure"
                onClick={() => {
                  followMessages.current = true;
                  void sendMessage("重试");
                }}
                disabled={
                  Boolean(historyMutation) ||
                  !models.some(
                    (option) => option.id === modelProfile && option.configured,
                  )
                }
              >
                <RotateCcw size={14} />
                <span>重试原需求</span>
              </button>
            )}
          {payload.events.some((event) => event.osmAttribution) && (
            <p className="map-attribution">
              地图数据：
              <a
                href="https://www.openstreetmap.org/copyright"
                target="_blank"
                rel="noopener noreferrer"
              >
                © OpenStreetMap contributors
              </a>
            </p>
          )}
          {payload.itinerary && !isSending && (() => {
            const effectiveItineraryStatus = payload.itineraryStatus ?? runStatus;
            const isFailedDraft = ["failed", "timeout", "cancelled"].includes(effectiveItineraryStatus);
            if (isFailedDraft) {
              return (
                <SpotlightCard className="trip-summary-spotlight">
                  <section className="trip-summary trip-summary-failed" aria-label="未通过校验的草稿说明">
                    <div className="trip-summary-heading">
                      <MapPin size={20} />
                      <div>
                        <h2>{payload.itinerary.destination}</h2>
                        <span>
                          {payload.itinerary.dateRange} ·{" "}
                          {payload.itinerary.travelers === null
                            ? "人数待确认"
                            : `${payload.itinerary.travelers} 位旅行者`}
                        </span>
                      </div>
                      <StatusPill status={effectiveItineraryStatus} />
                    </div>
                    <p>
                      本次规划未能通过一致性校验，以下仅保留内部待修草稿与问题记录，不作为可用行程或参考预算；请点击上方「重试原需求」重新生成。
                    </p>
                    <div className="trip-summary-actions">
                      <button onClick={() => openItinerary("sources")}>
                        <FileCheck2 size={15} />
                        查看校验与待确认详情
                        <ChevronRight size={14} />
                      </button>
                    </div>
                  </section>
                </SpotlightCard>
              );
            }
            return (
              <SpotlightCard className="trip-summary-spotlight">
                <section className="trip-summary" aria-label="当前行程摘要">
                  <div className="trip-summary-heading">
                    <MapPin size={20} />
                    <div>
                      <h2>{payload.itinerary.destination}</h2>
                      <span>
                        {payload.itinerary.dateRange} ·{" "}
                        {payload.itinerary.travelers === null
                          ? "人数待确认"
                          : `${payload.itinerary.travelers} 位旅行者`}
                      </span>
                    </div>
                    <StatusPill
                      status={effectiveItineraryStatus}
                      incomplete={
                        effectiveItineraryStatus === "submitted" &&
                        Boolean(payload.itinerary?.unconfirmed.length)
                      }
                      partial={effectiveItineraryStatus === "budget" || effectiveItineraryStatus === "stopped"}
                      label={
                        effectiveItineraryStatus === "submitted" &&
                        payload.itinerary.unconfirmed.length
                          ? "资料待补全"
                          : undefined
                      }
                    />
                  </div>
                  <p>{payload.itinerary.title}</p>
                  <div className="trip-summary-actions">
                    <MagneticButton type="button" maxShift={4} onClick={() => openItinerary("map")}>
                      <MapPin size={15} />
                      打开行程地图
                      <ChevronRight size={14} />
                    </MagneticButton>
                    <button onClick={() => openItinerary("days")}>
                      <CalendarDays size={15} />
                      {payload.itinerary.days.length} 天安排
                      <ChevronRight size={14} />
                    </button>
                    <button onClick={() => openItinerary("budget")}>
                      <WalletCards size={15} />
                      {payload.itinerary.estimatedCost === null ? (
                        "查看预算"
                      ) : (
                        <AnimatedCounter value={payload.itinerary.estimatedCost} formatter={formatCurrency} />
                      )}
                      <ChevronRight size={14} />
                    </button>
                    <button onClick={() => openItinerary("sources")}>
                      <FileCheck2 size={15} />
                      来源与待确认
                      <ChevronRight size={14} />
                    </button>
                  </div>
                {!itineraryReadOnly && payload.itineraryRunId && (
                <div className="trip-export-actions" aria-label="离线导出">
                  <span>带上这份行程</span>
                  <a
                    href={api.exportItineraryUrl(
                      payload.itineraryRunId,
                      "markdown",
                    )}
                    download
                  >
                    <Download size={14} />
                    Markdown
                  </a>
                  <a
                    href={api.exportItineraryUrl(
                      payload.itineraryRunId,
                      "ics",
                    )}
                    download
                  >
                    <CalendarDays size={14} />
                    日历 ICS
                  </a>
                  <a
                    href={api.exportItineraryUrl(
                      payload.itineraryRunId,
                      "html",
                    )}
                    download
                  >
                    <Download size={14} />
                    离线 HTML
                  </a>
                  <button
                    type="button"
                    onClick={() => {
                      if (!openItineraryPrintView(payload.itinerary!)) {
                        pushToast({
                          title: "无法打开打印预览",
                          description: "浏览器拦截了新窗口，请允许此站点打开打印预览。",
                          tone: "error",
                        });
                      } else {
                        pushToast({ title: "已打开行程打印视图", tone: "info" });
                      }
                    }}
                  >
                    <Printer size={14} />
                    打印 / 另存 PDF
                  </button>
                  <MagneticButton
                    type="button"
                    maxShift={4}
                    onClick={() => setShareOpen(true)}
                  >
                    <Share2 size={14} />
                    微信分享长图
                  </MagneticButton>
                </div>
              )}
            </section>
            </SpotlightCard>
            );
          })()}
          {payload.itinerary && (
            <ShareCardDialog
              open={shareOpen}
              itinerary={payload.itinerary}
              onClose={() => setShareOpen(false)}
            />
          )}
        </div>
      )}
    </div>
  );

  if (isEmpty) return scrollBody;
  return (
    <div className="group-chat-frame" role="region" aria-label="群聊消息框">
      <div className="group-chat-frame-bar">
        <span className="group-chat-frame-title">多助手群聊窗口</span>
        <span className="group-chat-frame-meta">
          共 {roundCount} 轮对话{isSending ? " · 实时更新中" : ""}
        </span>
      </div>
      {scrollBody}
    </div>
  );
}
