import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Trash2 } from "lucide-react";
import { CapabilityStatusPanel } from "../../components/CapabilityStatusPanel";
import { MemoryManagerPanel } from "../../components/MemoryManagerPanel";
import { OriginPicker } from "../../components/OriginPicker";
import { RuntimeConfigPanel } from "../../components/RuntimeConfigPanel";
import { UsageDashboardPanel } from "../../components/UsageDashboardPanel";
import { DestinationIdeas } from "../../components/DestinationIdeas";
import { WorkbenchDialog } from "../../components/WorkbenchDialog";
import { buildOfflineTripId, clearOfflineTrips, formatOfflineSizeKb, removeOfflineTrip, saveOfflineTrip } from "../../lib/offlineCache";
import { isFailedRunStatus } from "../../lib/failedDraft";
import { pushToast } from "../../lib/motionPrimitives";
import { resolveOrigin } from "../../lib/origin";
import type { WorkbenchController } from "./useWorkbenchController";
import { ExpandableCard } from "../../components/motion";

export function SettingsDialog({
  workbench,
}: {
  workbench: WorkbenchController;
}) {
  const {
    activeDialog,
    setActiveDialog,
    setDraft,
    origin,
    setOrigin,
    setTripPlanDraft,
    setModelLabel,
    modelProfile,
    setModelProfile,
    models,
    setModels,
    modelsError,
    setModelsError,
    isLive,
    isOffline,
    publicMode,
    isSending,
    runStatus,
    historyMutation,
    composerRef,
    payload,
    offlineTrips,
    itineraryReadOnly,
    setOfflineTrips,
    installPromptEvent,
    setInstallPromptEvent,
  } = workbench;
  const [capabilityRefreshKey, setCapabilityRefreshKey] = useState(0);
  const [runtimeDirty, setRuntimeDirty] = useState(false);
  const [runtimeSaving, setRuntimeSaving] = useState(false);
  const [confirmDiscard, setConfirmDiscard] = useState(false);
  const discardAlertRef = useRef<HTMLDivElement | null>(null);
  const continueEditingBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!confirmDiscard) return;
    discardAlertRef.current?.scrollIntoView({ block: "nearest" });
    continueEditingBtnRef.current?.focus();
  }, [confirmDiscard]);

  const handleDirtyChange = useCallback((dirty: boolean) => {
    setRuntimeDirty(dirty);
    if (!dirty) setConfirmDiscard(false);
  }, []);

  const canClose = () => {
    if (activeDialog === "settings" && runtimeSaving) {
      pushToast({ title: "正在保存配置，请稍候…", tone: "info" });
      return false;
    }
    if (activeDialog === "settings" && runtimeDirty) {
      setConfirmDiscard(true);
      return false;
    }
    return true;
  };

  const forceClose = () => {
    setConfirmDiscard(false);
    setRuntimeDirty(false);
    setActiveDialog(null);
  };

  const requestClose = () => {
    if (!canClose()) return;
    forceClose();
  };

  return (
    <WorkbenchDialog
      title={activeDialog === "settings" ? "规划设置" : "目的地灵感"}
      canClose={canClose}
      onClose={forceClose}
    >
      <div className="dialog-content">
        {activeDialog === "settings" ? (
          <>
            {confirmDiscard && (
              <div
                ref={discardAlertRef}
                className="runtime-load-error runtime-discard-alert"
                role="alert"
              >
                <span>模型或外部工具配置有未保存修改，确定放弃并关闭吗？</span>
                <div className="runtime-actions">
                  <button
                    ref={continueEditingBtnRef}
                    type="button"
                    className="runtime-reset-btn"
                    onClick={() => setConfirmDiscard(false)}
                  >
                    继续编辑
                  </button>
                  <button
                    type="button"
                    className="runtime-reset-btn"
                    onClick={forceClose}
                  >
                    放弃并关闭
                  </button>
                </div>
              </div>
            )}
            <OriginPicker
              value={origin}
              onChange={(selection) => {
                const previous = resolveOrigin(origin)?.city.name ?? "";
                const next = resolveOrigin(selection)?.city.name ?? "";
                setOrigin(selection);
                setTripPlanDraft(draft => draft.origin === previous ? { ...draft, origin: next } : draft);
              }}
              disabled={isSending || Boolean(historyMutation)}
            />
            {isLive ? (
              <label className="settings-model">
                <span>本次使用的模型</span>
                <select
                  aria-label="选择本次使用的模型"
                  value={modelProfile}
                  disabled={isSending || models.length === 0}
                  onChange={(event) => {
                    setModelProfile(event.target.value);
                    setModelLabel(
                      models.find((option) => option.id === event.target.value)
                        ?.label ?? event.target.value,
                    );
                  }}
                >
                  {models.length === 0 && (
                    <option value={modelProfile}>
                      {modelsError ? "模型暂时不可用" : "正在载入模型…"}
                    </option>
                  )}
                  {models.map((option) => (
                    <option
                      key={option.id}
                      value={option.id}
                      disabled={!option.configured}
                    >
                      {option.label}
                      {option.configured ? "" : "（未配置）"}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <p className="replay-label">离线回放</p>
            )}
            {isLive && !isOffline ? (
              <>
                <CapabilityStatusPanel profileId={modelProfile} refreshKey={capabilityRefreshKey} />
                <RuntimeConfigPanel
                  onDirtyChange={handleDirtyChange}
                  onBusyChange={setRuntimeSaving}
                  onSaved={({ defaultProfile, defaultChanged, models: nextModels }) => {
                    setModels(nextModels);
                    setModelsError(false);
                    const currentOption = nextModels.find((item) => item.id === modelProfile);
                    const defaultOption = nextModels.find((item) => item.id === defaultProfile);
                    const shouldSwitchToDefault =
                      defaultChanged ||
                      !currentOption ||
                      (!currentOption.configured && Boolean(defaultOption?.configured));
                    const nextId = shouldSwitchToDefault ? defaultProfile : modelProfile;
                    setModelProfile(nextId);
                    setModelLabel(
                      nextModels.find((item) => item.id === nextId)?.label ?? nextId,
                    );
                    setCapabilityRefreshKey((value) => value + 1);
                  }}
                />
                <MemoryManagerPanel />
                <UsageDashboardPanel />
              </>
            ) : isLive && isOffline ? (
              <p className="replay-label">当前处于离线状态，恢复网络连接后可管理服务端模型配置、长期记忆与统计。</p>
            ) : null}
            {publicMode === false && (
              <section className="offline-settings-card" aria-label="离线伴游与缓存">
              <div className="offline-settings-head">
                <strong>离线伴游与 PWA 缓存</strong>
                <span>{offlineTrips.length}/3 份 · 约 {formatOfflineSizeKb(offlineTrips)} KB</span>
              </div>
              <p>每次规划完成后自动离线保存最近 3 份完整行程，断网时仍可查看便携日程、坐标路线与大字问路卡。</p>
              {offlineTrips.length > 0 && (
                <ul className="offline-trip-list" aria-label="已缓存的离线行程">
                  {offlineTrips.map((trip) => (
                    <li key={trip.id} className="offline-trip-row">
                      <div className="offline-trip-meta">
                        <strong>{trip.title}</strong>
                        <small>{[trip.destination, trip.dateRange].filter(Boolean).join(" · ")}</small>
                      </div>
                      <button
                        type="button"
                        className="offline-trip-delete"
                        aria-label={`删除离线缓存：${trip.title}`}
                        onClick={() => {
                          const remaining = removeOfflineTrip(trip.id);
                          setOfflineTrips(remaining);
                          pushToast({ title: "已删除离线缓存", description: trip.title, tone: "info" });
                        }}
                      >
                        <Trash2 size={14} />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              <div className="offline-settings-actions">
                {!itineraryReadOnly && payload.itinerary && !isFailedRunStatus(payload.itineraryStatus ?? runStatus) && payload.itineraryRunId && (
                  <button
                    type="button"
                    onClick={() => {
                      const targetRunId = payload.itineraryRunId;
                      if (!targetRunId || isFailedRunStatus(payload.itineraryStatus ?? runStatus) || !payload.itinerary) return;
                      const expectedId = buildOfflineTripId(targetRunId, payload.itinerary);
                      const prevSavedAt = offlineTrips.find((entry) => entry.id === expectedId)?.savedAt;
                      const next = saveOfflineTrip({
                        runId: targetRunId,
                        itinerary: payload.itinerary,
                      });
                      setOfflineTrips(next);
                      const updatedEntry = next.find((entry) => entry.id === expectedId);
                      if (updatedEntry && updatedEntry.savedAt !== prevSavedAt) {
                        pushToast({ title: "已离线缓存当前行程", description: "断网时仍可在便携模式查看", tone: "success" });
                      } else {
                        pushToast({ title: "浏览器存储空间不足", description: "未能保存当前行程，原有缓存已保留", tone: "error" });
                      }
                    }}
                  >
                    立即缓存当前行程
                  </button>
                )}
                {offlineTrips.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      clearOfflineTrips();
                      setOfflineTrips([]);
                      pushToast({ title: "已清空离线行程缓存", tone: "info" });
                    }}
                  >
                    清空离线缓存
                  </button>
                )}
              </div>
              </section>
            )}
            {installPromptEvent && (
              <section className="offline-settings-card" aria-label="安装应用">
                <div className="offline-settings-actions">
                  <button
                    type="button"
                    className="is-primary"
                    onClick={() => {
                      void installPromptEvent.prompt().finally(() => setInstallPromptEvent(null));
                    }}
                  >
                    安装到桌面 / 主屏幕
                  </button>
                </div>
              </section>
            )}
            <ExpandableCard
              className="privacy-notice"
              title="资料与隐私说明"
              subtitle="模型与第三方查询数据边界"
            >
              <p>
                规划需求会发送到本次选择的模型服务；使用本地模型时由本机 Ollama
                处理。查询天气、地图、铁路、住宿和攻略时，会向相应供应商发送查询所需的地点、日期等信息。
              </p>
              <p>
                历史对话和行程保存在运行后端的电脑上。“隐藏最近对话”仅改变列表可见性，可撤销；源文件和记忆仍保留。打开外部导航或来源链接时，将进入相应第三方服务。
              </p>
            </ExpandableCard>
            <button
              className="send-button settings-done"
              onClick={requestClose}
            >
              完成设置
              <Check size={16} />
            </button>
          </>
        ) : (
          <DestinationIdeas
            onSelect={(prompt) => {
              setDraft(prompt);
              setActiveDialog(null);
              window.requestAnimationFrame(() => composerRef.current?.focus());
            }}
          />
        )}
      </div>
    </WorkbenchDialog>
  );
}
