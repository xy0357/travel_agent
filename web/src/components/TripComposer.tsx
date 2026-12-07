import { useEffect, useRef, useState } from "react";
import type { ClipboardEvent, ChangeEvent, ReactNode, RefObject } from "react";
import {
  ArrowRight,
  ArrowUp,
  BookmarkPlus,
  Check,
  CornerUpLeft,
  ImageUp,
  Plus,
  Sparkles,
  Square,
  Trash2,
  Users,
  X,
} from "lucide-react";
import { api } from "../lib/api";
import { detectRednoteShareText } from "../lib/groupChat";
import { pushToast } from "../lib/motionPrimitives";
import { shouldSubmitMessage } from "../lib/ui";
import { inferWishlistCategory } from "../lib/workspace";
import type {
  GroupMediationPlan,
  ParsedPasteResponse,
  ParsedRednotePlace,
  ReplyReference,
} from "../types";
import type { AddWishlistInput } from "../features/workbench/useWishlist";
import { ExpandableToolbar, MagneticButton } from "./motion";

interface TripComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  busy: boolean;
  canSend: boolean;
  firstMessage: boolean;
  inputRef: RefObject<HTMLTextAreaElement | null>;
  replyTarget?: ReplyReference | null;
  onClearReply?: () => void;
  onInsertMention?: (mention: string) => void;
  skipMemory?: boolean;
  onToggleSkipMemory?: (next: boolean) => void;
  deepResearch?: boolean;
  onToggleDeepResearch?: (next: boolean) => void;
  onImportBooking?: (rawText: string) => void;
  onSendPrompt?: (prompt: string) => void;
  onAddWishlist?: (item: AddWishlistInput) => void;
  isOffline?: boolean;
  sessionId?: string;
  runId?: string;
  itineraryRunId?: string;
  destination?: string;
  daysCount?: number;
  modelProfile?: string;
  children: ReactNode;
}

const MEDIATION_PRESETS: readonly { role: string; preferences: string; constraints: string[] }[] = [
  { role: "老人/长辈", preferences: "每天少走路、平缓无陡坡、留出午休时间", constraints: ["控步数/平缓无陡坡", "留出午后休憩窗口"] },
  { role: "孩子/亲子", preferences: "想去动物园/乐园、互动打卡时间充裕", constraints: ["包含亲子乐园/互动场馆"] },
  { role: "同伴/年轻人", preferences: "想去夜市吃夜宵、潮流街区打卡拍照", constraints: ["夜间美食/潮流打卡自由度"] },
  { role: "摄影/慢逛", preferences: "日落机位慢拍、逛老街喝咖啡", constraints: ["预留黄昏观景与自由慢逛时段"] },
];

async function readImageFileAsDataUrl(file: File): Promise<string> {
  const rawUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("读取图片失败"));
    reader.readAsDataURL(file);
  });
  if (typeof Image === "undefined" || typeof document === "undefined") {
    return rawUrl;
  }
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("解析图片失败"));
      el.src = rawUrl;
    });
    const maxDim = 1280;
    const scale = Math.min(1, maxDim / Math.max(img.width || 1, img.height || 1));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(img.width * scale));
    canvas.height = Math.max(1, Math.round(img.height * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) return rawUrl;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.82);
  } catch {
    return rawUrl;
  }
}

const QUICK_MENTIONS = ["@本地模型", "@12306", "@飞猪", "@高德", "@攻略", "@点点", "@小红书", "@气象"] as const;

export function TripComposer({
  value,
  onChange,
  onSend,
  onStop,
  busy,
  canSend,
  firstMessage,
  inputRef,
  replyTarget,
  onClearReply,
  onInsertMention,
  skipMemory = false,
  onToggleSkipMemory,
  deepResearch = false,
  onToggleDeepResearch,
  onImportBooking,
  onSendPrompt,
  onAddWishlist,
  isOffline = false,
  sessionId,
  runId,
  itineraryRunId,
  destination,
  daysCount,
  modelProfile,
  children,
}: TripComposerProps) {
  useEffect(() => {
    const input = inputRef.current;
    if (!input) return;
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, firstMessage ? 180 : 120)}px`;
  }, [value, firstMessage, inputRef]);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pasteRequestSeqRef = useRef(0);
  const mediateRequestSeqRef = useRef(0);
  const [dismissedMentionAt, setDismissedMentionAt] = useState<string | null>(null);
  const [showBookingImport, setShowBookingImport] = useState(false);
  const [bookingText, setBookingText] = useState("");
  const [pasteBusy, setPasteBusy] = useState(false);
  const [pasteError, setPasteError] = useState<string | null>(null);
  const [pasteImagePreview, setPasteImagePreview] = useState<string | null>(null);
  const [pasteResult, setPasteResult] = useState<ParsedPasteResponse | null>(null);
  const [selectedPastePlaceIds, setSelectedPastePlaceIds] = useState<string[]>([]);
  const [showMediateBox, setShowMediateBox] = useState(false);
  const [mediateMembers, setMediateMembers] = useState<
    { role: string; preferences: string; constraints: string[] }[]
  >([
    { role: "老人/长辈", preferences: "少走路、平缓少台阶", constraints: ["控步数/平缓无陡坡"] },
    { role: "孩子/亲子", preferences: "想去动物园或乐园", constraints: ["包含亲子乐园/互动场馆"] },
  ]);
  const [mediateBusy, setMediateBusy] = useState(false);
  const [mediateError, setMediateError] = useState<string | null>(null);
  const [mediationPlan, setMediationPlan] = useState<GroupMediationPlan | null>(null);

  const mentionMatch = !firstMessage ? value.match(/(?:^|\s)@([^\s@]{0,12})$/) : null;
  const activeMentionTail = mentionMatch?.[0] ?? null;
  const filteredMentions =
    mentionMatch && dismissedMentionAt !== value
      ? QUICK_MENTIONS.filter((m) => m.slice(1).toLowerCase().includes(mentionMatch[1].toLowerCase()))
      : [];

  const applyPopupMention = (mention: string) => {
    if (!mentionMatch) return;
    const rawTail = `@${mentionMatch[1]}`;
    const idx = value.lastIndexOf(rawTail);
    const next = idx >= 0 ? `${value.slice(0, idx)}${mention} ` : `${value}${mention} `;
    setDismissedMentionAt(null);
    onChange(next);
    requestAnimationFrame(() => inputRef.current?.focus());
  };

  const MAX_IMAGE_BYTES = 2 * 1024 * 1024;

  const handleImageAnalysis = async (file: File) => {
    if (isOffline) return;
    if (file.size > MAX_IMAGE_BYTES) {
      const msg = "图片大小不能超过 2 MiB，请压缩或裁剪后再试";
      setPasteError(msg);
      pushToast({ title: "图片体积超出限制", description: msg, tone: "error" });
      return;
    }
    const seq = ++pasteRequestSeqRef.current;
    setPasteBusy(true);
    setPasteError(null);
    try {
      const dataUrl = await readImageFileAsDataUrl(file);
      if (seq !== pasteRequestSeqRef.current) return;
      setPasteImagePreview(dataUrl);
      const parsed = await api.parsePaste({
        mode: "booking_image",
        image_data_url: dataUrl,
        run_id: itineraryRunId ?? runId,
        model_profile: modelProfile,
      });
      if (seq !== pasteRequestSeqRef.current) return;
      setPasteResult(parsed);
      if (parsed.lock_text) {
        setBookingText(parsed.lock_text);
      }
      setShowBookingImport(false);
    } catch (error) {
      if (seq === pasteRequestSeqRef.current) {
        setPasteError(error instanceof Error ? error.message : "订单截图解析失败，可手动粘贴文本");
      }
    } finally {
      if (seq === pasteRequestSeqRef.current) {
        setPasteBusy(false);
      }
    }
  };

  const handleRednoteShareParse = async (rawText: string) => {
    if (isOffline) return;
    const seq = ++pasteRequestSeqRef.current;
    setPasteBusy(true);
    setPasteError(null);
    setPasteImagePreview(null);
    try {
      const parsed = await api.parsePaste({
        mode: "rednote_share",
        text: rawText,
        destination,
        run_id: itineraryRunId ?? runId,
      });
      if (seq !== pasteRequestSeqRef.current) return;
      setPasteResult(parsed);
      const places = parsed.places ?? [];
      setSelectedPastePlaceIds(places.map((p) => p.id));
    } catch (error) {
      if (seq === pasteRequestSeqRef.current) {
        setPasteError(error instanceof Error ? error.message : "分享口令解析失败");
      }
    } finally {
      if (seq === pasteRequestSeqRef.current) {
        setPasteBusy(false);
      }
    }
  };

  const handlePaste = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    if (isOffline) return;
    const items = Array.from(event.clipboardData?.items ?? []);
    const imgItem = items.find((item) => item.type.startsWith("image/"));
    if (imgItem) {
      const file = imgItem.getAsFile();
      if (file) {
        event.preventDefault();
        void handleImageAnalysis(file);
        return;
      }
    }
    const text = event.clipboardData?.getData("text/plain") ?? "";
    if (text && detectRednoteShareText(text)) {
      void handleRednoteShareParse(text);
    }
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) void handleImageAnalysis(file);
  };

  const runMediation = async () => {
    if (isOffline) {
      setMediateError("离线模式下暂不支持多人协调生成。");
      return;
    }
    const validMembers = mediateMembers.filter((m) => m.role.trim() && m.preferences.trim());
    if (validMembers.length < 2) {
      setMediateError("请至少填写两位同行成员及诉求。");
      return;
    }
    const seq = ++mediateRequestSeqRef.current;
    setMediateBusy(true);
    setMediateError(null);
    try {
      const res = await api.mediateGroup({
        members: validMembers,
        destination,
        days: daysCount,
      });
      if (seq !== mediateRequestSeqRef.current) return;
      if (!res.ok || !res.mediation) {
        setMediateError(res.message ?? "未能生成调解方案");
        setMediationPlan(null);
      } else {
        setMediationPlan(res.mediation);
      }
    } catch (error) {
      if (seq === mediateRequestSeqRef.current) {
        setMediateError(error instanceof Error ? error.message : "生成调解方案失败");
      }
    } finally {
      if (seq === mediateRequestSeqRef.current) {
        setMediateBusy(false);
      }
    }
  };

  useEffect(() => {
    pasteRequestSeqRef.current += 1;
    mediateRequestSeqRef.current += 1;
    setPasteBusy(false);
    setPasteResult(null);
    setPasteImagePreview(null);
    setPasteError(null);
    setSelectedPastePlaceIds([]);
    setShowBookingImport(false);
    setBookingText("");
    setShowMediateBox(false);
    setMediateBusy(false);
    setMediateError(null);
    setMediationPlan(null);
  }, [sessionId]);

  const selectedPastePlaces: ParsedRednotePlace[] =
    pasteResult?.places?.filter((p) => selectedPastePlaceIds.includes(p.id)) ?? [];

  const clearPasteCard = () => {
    pasteRequestSeqRef.current += 1;
    setPasteBusy(false);
    setPasteResult(null);
    setPasteImagePreview(null);
    setPasteError(null);
    setSelectedPastePlaceIds([]);
  };

  return (
    <form className="composer" onSubmit={(event) => { event.preventDefault(); if (canSend) onSend(); }}>
      {replyTarget && (
        <div className="reply-quote-bar" role="status" aria-label="正在回复的工具结果">
          <CornerUpLeft size={14} aria-hidden="true" />
          <span>回复 {replyTarget.summary}</span>
          {onClearReply && (
            <button
              type="button"
              className="reply-quote-clear"
              onClick={onClearReply}
              aria-label="取消引用"
              title="取消引用"
            >
              <X size={14} />
            </button>
          )}
        </div>
      )}
      {filteredMentions.length > 0 && (
        <div className="mention-suggest-popover" role="listbox" aria-label="选择提及成员">
          {filteredMentions.map((mention) => (
            <button
              key={mention}
              type="button"
              role="option"
              aria-selected="false"
              className="mention-suggest-option"
              onClick={() => applyPopupMention(mention)}
            >
              {mention}
            </button>
          ))}
        </div>
      )}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        className="sr-only"
        aria-label="上传预订截图"
        onChange={handleFileChange}
      />
      <label className="sr-only" htmlFor="travel-request">输入旅行需求</label>
      <textarea
        id="travel-request"
        ref={inputRef}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onPaste={handlePaste}
        onKeyDown={(event) => {
          if (event.key === "Escape" && activeMentionTail) {
            event.preventDefault();
            setDismissedMentionAt(value);
            return;
          }
          if (shouldSubmitMessage({ key: event.key, shiftKey: event.shiftKey, isComposing: event.nativeEvent.isComposing, keyCode: event.nativeEvent.keyCode })) {
            event.preventDefault();
            if (canSend) onSend();
          }
        }}
        placeholder={
          busy
            ? "模型运行中也可随时插话或回复某条结果，发送后将在下一步前接住新要求…"
            : firstMessage
              ? "想去哪里、什么时候出发？支持直接 Ctrl+V 粘贴订单截图或小红书口令…"
              : "继续聊聊、Ctrl+V 粘贴订单截图或小红书口令，或 @本地模型 / @12306 调整行程…"
        }
        rows={firstMessage ? 2 : 1}
        aria-label="输入旅行需求"
        aria-describedby="composer-guidance"
      />
      <ExpandableToolbar label="工具与@" defaultOpen={false}>
        <div className="composer-mentions" aria-label="快捷工具与提及">
          {!firstMessage &&
            onInsertMention &&
            QUICK_MENTIONS.map((mention) => (
              <button
                key={mention}
                type="button"
                className="composer-mention-chip"
                onClick={() => onInsertMention(mention)}
              >
                {mention}
              </button>
            ))}
          <button
            type="button"
            className="composer-mention-chip is-import"
            disabled={busy || pasteBusy || isOffline}
            onClick={() => setShowBookingImport((open) => !open)}
          >
            导入凭证/口令
          </button>
          <button
            type="button"
            className="composer-mention-chip is-import"
            disabled={busy || pasteBusy || isOffline}
            onClick={() => fileInputRef.current?.click()}
            title="选择 12306 / 机票 / 酒店订单截图"
          >
            <ImageUp size={12} aria-hidden="true" />
            <span>截图识单</span>
          </button>
          <button
            type="button"
            className="composer-mention-chip is-mediate"
            disabled={busy || isOffline}
            onClick={() => setShowMediateBox((open) => !open)}
          >
            <Users size={12} aria-hidden="true" />
            <span>多人协调</span>
          </button>
        </div>
      </ExpandableToolbar>
      {(pasteBusy || pasteError || pasteResult) && (
        <div className="paste-preview-card" role="region" aria-label="粘贴内容解析结果">
          <div className="paste-preview-head">
            <strong>
              {pasteBusy
                ? "正在解析粘贴内容…"
                : pasteResult?.mode === "rednote_share"
                  ? `小红书分享拆解：${pasteResult.note_title ?? "攻略笔记"}`
                  : "订单凭证解析"}
            </strong>
            <button type="button" className="reply-quote-clear" onClick={clearPasteCard} aria-label="关闭解析卡片">
              <X size={13} />
            </button>
          </div>
          {pasteError && <p className="paste-error-text">{pasteError}</p>}
          {pasteImagePreview && (
            <div className="paste-image-row">
              <img src={pasteImagePreview} alt="订单截图预览" className="paste-thumb" />
              <div className="paste-image-meta">
                {pasteResult?.message && <p>{pasteResult.message}</p>}
                {pasteResult?.mode === "booking_image" && (
                  <div className="paste-lock-edit">
                    <input
                      type="text"
                      value={bookingText}
                      onChange={(e) => setBookingText(e.target.value)}
                      placeholder="补充或确认：如 2026年5月1日 G7012次 上海虹桥08:10-南京南09:42 二等座"
                    />
                    <button
                      type="button"
                      className="booking-import-submit"
                      disabled={!bookingText.trim() || busy || isOffline}
                      onClick={() => {
                        const raw = bookingText.trim();
                        if (!raw) return;
                        if (onImportBooking) {
                          onImportBooking(raw);
                        } else {
                          onChange(value ? `${value}\n锁定已订：${raw}` : `锁定已订：${raw}`);
                        }
                        clearPasteCard();
                      }}
                    >
                      锁定到行程
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}
          {pasteResult?.mode === "rednote_share" && (
            <div className="paste-rednote-body">
              {pasteResult.places && pasteResult.places.length > 0 ? (
                <>
                  <ul className="paste-places-list">
                    {pasteResult.places.map((place) => {
                      const checked = selectedPastePlaceIds.includes(place.id);
                      return (
                        <li key={place.id} className={checked ? "is-checked" : ""}>
                          <label>
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() =>
                                setSelectedPastePlaceIds((prev) =>
                                  prev.includes(place.id)
                                    ? prev.filter((id) => id !== place.id)
                                    : [...prev, place.id],
                                )
                              }
                            />
                            <span className="paste-place-name">{place.name}</span>
                            {place.proximity && (
                              <span className={`proximity-badge is-${place.proximity.tier}`}>
                                {place.proximity.label}
                              </span>
                            )}
                          </label>
                        </li>
                      );
                    })}
                  </ul>
                  <div className="booking-import-actions">
                    {onAddWishlist && (
                      <button
                        type="button"
                        className="booking-import-cancel"
                        disabled={selectedPastePlaces.length === 0}
                        onClick={() => {
                          selectedPastePlaces.forEach((place) =>
                            onAddWishlist({
                              name: place.name,
                              category: inferWishlistCategory(place.name, place.note || pasteResult.note_title || ""),
                              source_persona: "小红书",
                              note: place.note || pasteResult.note_title || "",
                            }),
                          );
                          clearPasteCard();
                        }}
                      >
                        <BookmarkPlus size={12} />
                        <span>收藏所选</span>
                      </button>
                    )}
                    <button
                      type="button"
                      className="booking-import-submit"
                      disabled={selectedPastePlaces.length === 0 || busy || isOffline}
                      onClick={() => {
                        const names = selectedPastePlaces.map((p) => `「${p.name}」`).join("、");
                        const prompt = `@本地模型 参考小红书分享笔记中的地点加入行程：${names}`;
                        if (!firstMessage && onSendPrompt) {
                          onSendPrompt(prompt);
                        } else {
                          onChange(value ? `${value}\n想去${names}` : `想去${names}`);
                        }
                        clearPasteCard();
                      }}
                    >
                      <Check size={12} />
                      <span>采纳到行程 ({selectedPastePlaces.length})</span>
                    </button>
                  </div>
                </>
              ) : (
                <p className="paste-empty-hint">已识别小红书分享口令，未检出明确店名或景点，可在输入框继续补充具体名称。</p>
              )}
            </div>
          )}
        </div>
      )}
      {showBookingImport && (
        <div className="booking-import-box" role="region" aria-label="粘贴已预订凭证或小红书口令">
          <textarea
            value={bookingText}
            onChange={(event) => setBookingText(event.target.value)}
            rows={2}
            placeholder="粘贴 12306 短信、航班信息、酒店确认单，或小红书分享口令/链接…"
            aria-label="已预订凭证或分享内容"
          />
          <div className="booking-import-actions">
            <button
              type="button"
              className="booking-import-cancel"
              onClick={() => {
                setShowBookingImport(false);
                setBookingText("");
              }}
            >
              取消
            </button>
            <button
              type="button"
              className="booking-import-submit"
              disabled={!bookingText.trim() || busy || pasteBusy || isOffline}
              onClick={() => {
                const raw = bookingText.trim();
                if (!raw) return;
                if (detectRednoteShareText(raw)) {
                  setShowBookingImport(false);
                  void handleRednoteShareParse(raw);
                  return;
                }
                if (onImportBooking) {
                  onImportBooking(raw);
                } else {
                  onChange(value ? `${value}\n锁定已订：${raw}` : `锁定已订：${raw}`);
                }
                setBookingText("");
                setShowBookingImport(false);
              }}
            >
              识别并应用
            </button>
          </div>
        </div>
      )}
      {showMediateBox && (
        <div className="group-mediate-box" role="region" aria-label="多人同行诉求协调">
          <div className="paste-preview-head">
            <strong>多人同行诉求合并（「众口难调」调解）</strong>
            <button type="button" className="reply-quote-clear" onClick={() => setShowMediateBox(false)} aria-label="关闭多人协调">
              <X size={13} />
            </button>
          </div>
          <div className="mediate-presets">
            {MEDIATION_PRESETS.map((preset) => (
              <button
                key={preset.role}
                type="button"
                className="composer-mention-chip"
                onClick={() =>
                  setMediateMembers((prev) =>
                    prev.some((m) => m.role === preset.role) ? prev : [...prev, preset],
                  )
                }
              >
                + {preset.role}
              </button>
            ))}
          </div>
          <div className="mediate-member-rows">
            {mediateMembers.map((member, idx) => (
              <div key={idx} className="mediate-member-row">
                <input
                  type="text"
                  className="mediate-role-input"
                  value={member.role}
                  placeholder="角色（如：老人）"
                  onChange={(e) =>
                    setMediateMembers((prev) =>
                      prev.map((m, i) => (i === idx ? { ...m, role: e.target.value } : m)),
                    )
                  }
                />
                <input
                  type="text"
                  className="mediate-pref-input"
                  value={member.preferences}
                  placeholder="偏好/禁忌（如：少走路、不爬山）"
                  onChange={(e) =>
                    setMediateMembers((prev) =>
                      prev.map((m, i) => (i === idx ? { ...m, preferences: e.target.value } : m)),
                    )
                  }
                />
                {mediateMembers.length > 2 && (
                  <button
                    type="button"
                    className="mediate-remove-btn"
                    onClick={() => setMediateMembers((prev) => prev.filter((_, i) => i !== idx))}
                    aria-label="删除成员"
                  >
                    <Trash2 size={12} />
                  </button>
                )}
              </div>
            ))}
          </div>
          {mediateError && <p className="paste-error-text">{mediateError}</p>}
          {mediationPlan && (
            <div className="mediate-inline-preview">
              <p className="mediate-inline-title">{mediationPlan.headline}</p>
              <div className="mediate-inline-blocks">
                {mediationPlan.sharedBlocks.map((b, i) => (
                  <div key={`ms-${i}`} className="mediation-block is-shared">
                    <span className="mediation-kind-tag is-shared">全员同行</span> {b.slot} · {b.title.replace(/^全员同行段\s*·\s*/, "")}
                  </div>
                ))}
                {mediationPlan.splitBlocks.map((b, i) => (
                  <div key={`mp-${i}`} className="mediation-block is-split">
                    <span className="mediation-kind-tag is-split">分头活动</span> {b.slot}：{b.groups.map((g) => `${g.members}（${g.plan}）`).join(" ｜ ")}
                  </div>
                ))}
              </div>
            </div>
          )}
          <div className="booking-import-actions">
            <button
              type="button"
              className="booking-import-cancel"
              onClick={() =>
                setMediateMembers((prev) => [...prev, { role: "新成员", preferences: "", constraints: [] }])
              }
            >
              <Plus size={12} />
              <span>加一位</span>
            </button>
            <button
              type="button"
              className="booking-import-cancel"
              disabled={mediateBusy || isOffline}
              onClick={() => void runMediation()}
            >
              <Sparkles size={12} />
              <span>{mediateBusy ? "协调中…" : "生成调解方案"}</span>
            </button>
            {mediationPlan && (
              <button
                type="button"
                className="booking-import-submit"
                disabled={busy || isOffline}
                onClick={() => {
                  if (onSendPrompt) {
                    onSendPrompt(mediationPlan.planningPrompt);
                  } else {
                    onChange(mediationPlan.planningPrompt);
                  }
                  setShowMediateBox(false);
                }}
              >
                <Check size={12} />
                <span>按此折中规划</span>
              </button>
            )}
          </div>
        </div>
      )}
      <div className="composer-toolbar">
        <div className="composer-toolbar-left">
          {children}
          {onToggleSkipMemory && (
            <label className="memory-skip-toggle" title="仅本次提问不带入个人长期记忆">
              <input
                type="checkbox"
                checked={skipMemory}
                disabled={busy}
                onChange={(event) => onToggleSkipMemory(event.target.checked)}
              />
              <span>不带入个人记忆</span>
            </label>
          )}
          {onToggleDeepResearch && (
            <label className="memory-skip-toggle" title="同步等待小红书与点点深度攻略，细节更丰富但耗时更长">
              <input
                type="checkbox"
                checked={deepResearch}
                disabled={busy}
                onChange={(event) => onToggleDeepResearch(event.target.checked)}
              />
              <span>深度攻略</span>
            </label>
          )}
        </div>
        <div className="composer-actions-group">
          {busy && (
            <button type="button" className="stop-button" onClick={onStop}>
              <Square size={14} fill="currentColor" />
              停止规划
            </button>
          )}
          {busy ? (
            <MagneticButton
              type="submit"
              className="send-button steer-send-button"
              disabled={!canSend}
              aria-label="插话发送"
              title="发送新要求并切换规划"
            >
              <span>插话发送</span>
              <ArrowUp size={16} />
            </MagneticButton>
          ) : (
            <MagneticButton type="submit" className="send-button" disabled={!canSend} aria-label="发送消息" title="发送消息">
              {firstMessage ? <><span>开始规划</span><ArrowRight size={16} /></> : <ArrowUp size={18} />}
            </MagneticButton>
          )}
        </div>
      </div>
    </form>
  );
}
