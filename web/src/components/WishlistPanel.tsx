import { useState } from "react";
import { BookmarkPlus, CalendarPlus, GripVertical, Plus, Trash2, Utensils, MapPin } from "lucide-react";
import type { Itinerary } from "../types";
import { buildWishlistAddPrompt, startNativeDrag, setActiveDrag } from "../lib/workspace";
import type { WishlistCategory, WishlistItem } from "../lib/workspace";
import type { AddWishlistInput } from "../features/workbench/useWishlist";
import { ContextMenu, MarqueeSelectable } from "./motion";
import { pushToast } from "../lib/motionPrimitives";

export function WishlistPanel({
  wishlist,
  itinerary,
  isUpdating,
  readOnly = false,
  onAddWishlistItem,
  onRemoveWishlistItem,
  onRemoveWishlistItems,
  onQuickEdit,
}: {
  wishlist: WishlistItem[];
  itinerary: Itinerary | null;
  isUpdating: boolean;
  readOnly?: boolean;
  onAddWishlistItem: (input: AddWishlistInput) => boolean;
  onRemoveWishlistItem: (id: string) => void;
  onRemoveWishlistItems?: (ids: string[]) => void;
  onQuickEdit?: (prompt: string) => void;
}) {
  const [nameInput, setNameInput] = useState("");
  const [categoryInput, setCategoryInput] = useState<WishlistCategory>("sight");
  const [noteInput, setNoteInput] = useState("");
  const days = itinerary?.days ?? [];
  const [selectedDays, setSelectedDays] = useState<Record<string, number>>({});
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [batchDay, setBatchDay] = useState(0);

  const visibleSelectedIds = selectedIds.filter((id) => wishlist.some((w) => w.id === id));
  const toggleSelectId = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  };

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    if (readOnly || !nameInput.trim()) return;
    const added = onAddWishlistItem({
      name: nameInput,
      category: categoryInput,
      source_persona: "手动添加",
      note: noteInput,
    });
    if (added) {
      setNameInput("");
      setNoteInput("");
    }
  };

  return (
    <div className="dock-body wishlist-panel" aria-label="景点与美食候选池">
      {!readOnly ? (
      <form className="wishlist-add-form" onSubmit={handleSubmit}>
        <div className="wishlist-form-row">
          <input
            type="text"
            value={nameInput}
            onChange={(event) => setNameInput(event.target.value)}
            placeholder="输入想去的景点或美食…"
            aria-label="输入候选景点或美食"
            maxLength={120}
          />
          <select
            aria-label="候选分类"
            value={categoryInput}
            onChange={(event) => setCategoryInput(event.target.value as WishlistCategory)}
          >
            <option value="sight">景点</option>
            <option value="food">美食</option>
            <option value="other">其他</option>
          </select>
        </div>
        <div className="wishlist-form-row">
          <input
            type="text"
            value={noteInput}
            onChange={(event) => setNoteInput(event.target.value)}
            placeholder="可选备注（如：傍晚夜景 / 特色小吃）"
            aria-label="候选备注"
            maxLength={200}
          />
          <button
            type="submit"
            className="wishlist-submit-btn"
            disabled={!nameInput.trim()}
          >
            <Plus size={14} />
            加入候选池
          </button>
        </div>
      </form>
      ) : (
        <p className="wishlist-hint" role="status">
          当前为离线只读模式，暂不可新增或删改候选池。
        </p>
      )}

      {wishlist.length === 0 ? (
        <div className="wishlist-empty">
          <BookmarkPlus size={22} />
          <p>还没有收藏候选景点或美食。</p>
          <small>
            可在上方手动添加，或在左侧群聊攻略、地图卡片中点「收藏」，再一键排入某一天或拖拽到日程。
          </small>
        </div>
      ) : (
        <>
          {days.length > 0 && (
            <p className="wishlist-hint">
              可直接拖拽卡片至「当前行程 / 逐日」中，或在空白处框选多张卡片（Shift/Ctrl 点选亦可）：
            </p>
          )}
          {visibleSelectedIds.length > 0 && !readOnly && (
            <div className="marquee-batch-bar" role="region" aria-label="批量操作选中的候选项">
              <span>已选中 {visibleSelectedIds.length} 项</span>
              <div className="marquee-batch-actions">
                {onQuickEdit && (
                  <>
                    {days.length > 1 && (
                      <select
                        aria-label="选择批量排入哪天"
                        value={Math.min(batchDay, days.length - 1)}
                        onChange={(e) => setBatchDay(Number(e.target.value))}
                      >
                        {days.map((day, idx) => (
                          <option key={`${day.date}-${idx}`} value={idx}>
                            第 {idx + 1} 天
                          </option>
                        ))}
                      </select>
                    )}
                    <button
                      type="button"
                      className="is-primary"
                      disabled={isUpdating}
                      onClick={() => {
                        const selectedItems = wishlist.filter((w) => visibleSelectedIds.includes(w.id));
                        const names = selectedItems.map((w) => w.name).join("、");
                        const targetDay = days.length > 0 ? Math.min(batchDay, days.length - 1) : null;
                        const prefix = targetDay !== null ? `将「${names}」一起排入第${targetDay + 1}天` : `将「${names}」一起加入行程`;
                        onQuickEdit(`@本地模型 ${prefix}，顺路衔接并更新预估预算`);
                        pushToast({ title: `已批量排入 ${selectedItems.length} 项`, description: names, tone: "success" });
                        setSelectedIds([]);
                      }}
                    >
                      批量排入{days.length > 0 ? `第${Math.min(batchDay, days.length - 1) + 1}天` : "行程"}
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={() => {
                    if (readOnly) return;
                    const idsToRemove = [...visibleSelectedIds];
                    if (onRemoveWishlistItems) {
                      onRemoveWishlistItems(idsToRemove);
                    } else {
                      for (const id of idsToRemove) onRemoveWishlistItem(id);
                    }
                    setSelectedIds([]);
                    pushToast({ title: `已移出 ${idsToRemove.length} 个候选项`, tone: "info" });
                  }}
                >
                  批量移除
                </button>
                <button type="button" onClick={() => setSelectedIds([])}>
                  取消
                </button>
              </div>
            </div>
          )}
          <MarqueeSelectable selectedIds={readOnly ? [] : visibleSelectedIds} onChangeSelection={readOnly ? () => {} : setSelectedIds}>
            <ul className="wishlist-list">
              {wishlist.map((item) => {
                const targetDay = selectedDays[item.id] ?? 0;
                const safeDay = days.length ? Math.min(targetDay, days.length - 1) : 0;
                const isSelected = !readOnly && visibleSelectedIds.includes(item.id);
                return (
                  <li
                    key={item.id}
                    className={`wishlist-card ${isSelected ? "marquee-selected" : ""}`.trim()}
                    draggable={!readOnly}
                    data-wishlist-id={item.id}
                    data-marquee-id={item.id}
                    onClick={(event) => {
                      if (readOnly) return;
                      if (event.shiftKey || event.ctrlKey || event.metaKey) {
                        event.preventDefault();
                        toggleSelectId(item.id);
                      }
                    }}
                    onDragStart={(event) => {
                      if (!readOnly) startNativeDrag(event, { kind: "wishlist-item", item });
                    }}
                    onDragEnd={() => setActiveDrag(null)}
                  >
                    <ContextMenu
                      ariaLabel={`${item.name} 候选操作`}
                      actions={[
                        ...(!readOnly && onQuickEdit
                          ? [
                              {
                                id: "wl-schedule",
                                label: days.length > 0 ? `排入第 ${safeDay + 1} 天` : "加入行程",
                                onSelect: () => {
                                  onQuickEdit(buildWishlistAddPrompt(item, days.length > 0 ? safeDay : null));
                                  pushToast({ title: `已提交「${item.name}」排程`, tone: "success" });
                                },
                              },
                            ]
                          : []),
                        {
                          id: "wl-copy",
                          label: "复制名称",
                          onSelect: () => {
                            void navigator.clipboard?.writeText(item.name);
                            pushToast({ title: `已复制「${item.name}」`, tone: "info" });
                          },
                        },
                        ...(!readOnly
                          ? [
                              {
                                id: "wl-remove",
                                label: "移出候选池",
                                danger: true,
                                dividerBefore: true,
                                onSelect: () => {
                                  onRemoveWishlistItem(item.id);
                                  pushToast({ title: `已移出「${item.name}」`, tone: "info" });
                                },
                              },
                            ]
                          : []),
                      ]}
                    >
                      <div className="wishlist-card-top">
                        <span className="drag-handle" aria-hidden="true" title="拖拽以排入日程">
                          <GripVertical size={14} />
                        </span>
                        <span className={`wishlist-cat-pill cat-${item.category}`}>
                          {item.category === "food" ? <Utensils size={11} /> : <MapPin size={11} />}
                          {item.category === "food" ? "美食" : item.category === "sight" ? "景点" : "其他"}
                        </span>
                        <strong>{item.name}</strong>
                        {item.source_persona && (
                          <small className="wishlist-source">{item.source_persona}</small>
                        )}
                        {!readOnly && (
                          <button
                            type="button"
                            className="wishlist-delete-btn"
                            onClick={() => onRemoveWishlistItem(item.id)}
                            title={`移除候选「${item.name}」`}
                            aria-label={`移除候选「${item.name}」`}
                          >
                            <Trash2 size={13} />
                          </button>
                        )}
                      </div>
                      {item.note && <p className="wishlist-note">{item.note}</p>}
                      {!readOnly && onQuickEdit && (
                        <div className="wishlist-schedule-row">
                          {days.length > 1 && (
                            <select
                              aria-label={`选择将${item.name}排入哪天`}
                              value={safeDay}
                              onChange={(event) =>
                                setSelectedDays((prev) => ({
                                  ...prev,
                                  [item.id]: Number(event.target.value),
                                }))
                              }
                            >
                              {days.map((day, idx) => (
                                <option key={`${day.date}-${idx}`} value={idx}>
                                  第 {idx + 1} 天
                                </option>
                              ))}
                            </select>
                          )}
                          <button
                            type="button"
                            className="wishlist-place-btn"
                            disabled={isUpdating}
                            onClick={() =>
                              onQuickEdit(
                                buildWishlistAddPrompt(item, days.length > 0 ? safeDay : null),
                              )
                            }
                          >
                            <CalendarPlus size={12} />
                            {days.length > 0 ? `排入第${safeDay + 1}天` : "加入行程"}
                          </button>
                        </div>
                      )}
                    </ContextMenu>
                  </li>
                );
              })}
            </ul>
          </MarqueeSelectable>
        </>
      )}
    </div>
  );
}
