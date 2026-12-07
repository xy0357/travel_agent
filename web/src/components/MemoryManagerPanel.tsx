import { useEffect, useState } from "react";
import { Plus, RefreshCw, Trash2 } from "lucide-react";
import { api } from "../lib/api";
import type { UserMemory } from "../types";

const CATEGORY_LABELS: Record<string, string> = {
  preference: "旅行偏好",
  constraint: "约束禁忌",
  profile: "个人背景",
};

export function MemoryManagerPanel() {
  const [memories, setMemories] = useState<UserMemory[]>([]);
  const [loading, setLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [content, setContent] = useState("");
  const [category, setCategory] = useState("preference");

  const refresh = async () => {
    setLoading(true);
    setError("");
    try {
      const items = await api.listMemories();
      setMemories(items);
    } catch {
      setError("长期记忆列表读取失败，请确认后端服务正在运行。");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

  const handleAdd = async (event: React.FormEvent) => {
    event.preventDefault();
    const trimmed = content.trim();
    if (!trimmed || submitting) return;
    setSubmitting(true);
    setError("");
    try {
      const created = await api.createMemory(trimmed, category);
      setMemories((current) => [created, ...current.filter((m) => m.memory_id !== created.memory_id)]);
      setContent("");
    } catch {
      setError("保存失败，请检查内容是否有效或稍后重试。");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (memoryId: string) => {
    if (deletingId) return;
    setDeletingId(memoryId);
    setError("");
    try {
      await api.deleteMemory(memoryId);
      setMemories((current) => current.filter((item) => item.memory_id !== memoryId));
    } catch {
      setError("删除记忆条目失败，可能已被移除。");
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <section className="memory-panel" aria-label="个人长期记忆">
      <div className="capability-panel-heading">
        <div>
          <h3>个人长期记忆</h3>
          <p>保存常用出发习惯或偏好，后续规划可自动带入，也可在发送前临时关闭。</p>
        </div>
        <button
          type="button"
          className="capability-refresh"
          onClick={() => void refresh()}
          disabled={loading}
          aria-label="刷新个人记忆"
        >
          <RefreshCw size={15} className={loading ? "is-spinning" : ""} />
          刷新
        </button>
      </div>

      <form className="memory-form" onSubmit={(event) => void handleAdd(event)}>
        <select
          aria-label="记忆分类"
          value={category}
          onChange={(event) => setCategory(event.target.value)}
          disabled={submitting}
        >
          <option value="preference">旅行偏好</option>
          <option value="constraint">约束禁忌</option>
          <option value="profile">个人背景</option>
        </select>
        <input
          type="text"
          value={content}
          maxLength={240}
          onChange={(event) => setContent(event.target.value)}
          placeholder="例如：不吃香菜、偏好靠窗高铁座位、带老人节奏偏慢"
          aria-label="新增个人记忆内容"
          disabled={submitting}
        />
        <button type="submit" disabled={!content.trim() || submitting}>
          <Plus size={15} />
          添加
        </button>
      </form>

      {error && (
        <p className="capability-feedback capability-error" role="alert">
          {error}
        </p>
      )}

      {loading && memories.length === 0 ? (
        <p className="capability-feedback" role="status">
          正在载入记忆条目…
        </p>
      ) : memories.length === 0 ? (
        <p className="capability-feedback">暂无个人记忆条目。</p>
      ) : (
        <ul className="memory-list">
          {memories.map((item) => (
            <li key={item.memory_id} className="memory-row">
              <div className="memory-row-copy">
                <div className="memory-row-meta">
                  <span className={`memory-badge cat-${item.category}`}>
                    {CATEGORY_LABELS[item.category] ?? item.category}
                  </span>
                  <small>{item.source === "manual" ? "手动添加" : "对话提炼"}</small>
                </div>
                <p>{item.content}</p>
              </div>
              <button
                type="button"
                className="memory-delete-btn"
                disabled={deletingId === item.memory_id}
                onClick={() => void handleDelete(item.memory_id)}
                aria-label={`删除记忆 ${item.content}`}
                title="删除此条记忆"
              >
                <Trash2 size={14} />
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
