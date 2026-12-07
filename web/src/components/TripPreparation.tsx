import { useEffect, useRef, useState } from "react";
import { Check, Plus, Save, Sparkles, Trash2, Users, X } from "lucide-react";
import { api, canonicalWorkspaceKey } from "../lib/api";
import type { Expense, WorkspaceDocument, WorkspaceState } from "../lib/workspace";
import {
  amountInCents,
  buildSmartChecklist,
  computeSettlements,
  preparationTemplate,
  totalExpenses,
} from "../lib/workspace";
import type { Itinerary } from "../types";
import { ExpandableCard } from "./motion";

const empty = (): WorkspaceDocument => ({ tasks: [], notes: "", expenses: [], companions: [], wishlist: [] });
const newId = () => `item-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
const money = (cents: number) => (cents / 100).toLocaleString("zh-CN", { style: "currency", currency: "CNY" });

type PrepSnapshot = Pick<WorkspaceDocument, "tasks" | "notes" | "expenses" | "companions">;
const prepSnapshot = (doc: WorkspaceDocument): PrepSnapshot => ({
  tasks: Array.isArray(doc.tasks) ? doc.tasks : [],
  notes: typeof doc.notes === "string" ? doc.notes : "",
  expenses: Array.isArray(doc.expenses) ? doc.expenses : [],
  companions: Array.isArray(doc.companions) ? doc.companions : [],
});
const prepFieldsEqual = (a: PrepSnapshot, b: PrepSnapshot) =>
  JSON.stringify(prepSnapshot(a as WorkspaceDocument)) ===
  JSON.stringify(prepSnapshot(b as WorkspaceDocument));

interface StoredWorkspaceDraft extends WorkspaceState {
  basePrep?: PrepSnapshot;
}

export function TripPreparation({
  runId,
  sessionId,
  budget,
  itinerary = null,
}: {
  runId?: string | null;
  sessionId?: string | null;
  budget: number | null;
  itinerary?: Itinerary | null;
}) {
  const [state, setState] = useState<WorkspaceState | null>(null);
  const [document, setDocument] = useState<WorkspaceDocument>(empty);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [task, setTask] = useState("");
  const [companionInput, setCompanionInput] = useState("");
  const [expense, setExpense] = useState("");
  const [amount, setAmount] = useState("");
  const [category, setCategory] = useState<Expense["category"]>("其他");
  const [paidBy, setPaidBy] = useState("");
  const [splitAmong, setSplitAmong] = useState<string[]>([]);
  const [reload, setReload] = useState(0);
  const active = useRef<AbortController | null>(null);
  const stateRef = useRef<WorkspaceState | null>(null);
  stateRef.current = state;
  const draftScope = canonicalWorkspaceKey(sessionId, runId);
  const draftKey = `journey.workspace-draft.${draftScope}`;
  const dirty = Boolean(state && JSON.stringify(document) !== JSON.stringify(state.document));

  const normalizeDoc = (doc: WorkspaceDocument): WorkspaceDocument => ({
    ...doc,
    companions: Array.isArray(doc.companions) ? doc.companions : [],
    wishlist: Array.isArray(doc.wishlist) ? doc.wishlist : [],
  });

  useEffect(() => {
    if ((!runId && !draftScope) || typeof window === "undefined") return undefined;
    const onSynced = (event: Event) => {
      const detail = (
        event as CustomEvent<{ runId?: string; workspaceKey?: string | null; state?: WorkspaceState }>
      ).detail;
      if (!detail || !detail.state) return;
      const matchesWorkspace =
        detail.workspaceKey && draftScope
          ? detail.workspaceKey === draftScope
          : detail.runId === runId;
      if (!matchesWorkspace) return;
      const prevSaved = stateRef.current;
      const syncedDoc = normalizeDoc(detail.state.document);
      const syncedState: WorkspaceState = {
        revision: typeof detail.state.revision === "number" ? detail.state.revision : 0,
        updated_at: detail.state.updated_at ?? null,
        document: syncedDoc,
      };
      setState(syncedState);
      setDocument((currentDoc) => {
        if (!prevSaved) return syncedDoc;
        const prevDoc = normalizeDoc(prevSaved.document);
        return {
          tasks:
            JSON.stringify(currentDoc.tasks) === JSON.stringify(prevDoc.tasks)
              ? syncedDoc.tasks
              : currentDoc.tasks,
          notes: currentDoc.notes === prevDoc.notes ? syncedDoc.notes : currentDoc.notes,
          expenses:
            JSON.stringify(currentDoc.expenses) === JSON.stringify(prevDoc.expenses)
              ? syncedDoc.expenses
              : currentDoc.expenses,
          companions:
            JSON.stringify(currentDoc.companions) === JSON.stringify(prevDoc.companions)
              ? syncedDoc.companions
              : currentDoc.companions,
          wishlist:
            JSON.stringify(currentDoc.wishlist) === JSON.stringify(prevDoc.wishlist)
              ? syncedDoc.wishlist
              : currentDoc.wishlist,
        };
      });
    };
    window.addEventListener("journey:workspace-synced", onSynced);
    return () => window.removeEventListener("journey:workspace-synced", onSynced);
  }, [runId, draftScope]);

  useEffect(() => {
    const controller = new AbortController();
    active.current = controller;
    setLoading(true); setError(""); setState(null); setDocument(empty());
    if (!runId) { setLoading(false); return; }
    void fetch(`/api/runs/${encodeURIComponent(runId)}/workspace`, { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error("准备资料暂时无法读取，请稍后重新载入。");
      const value = await response.json() as WorkspaceState;
      if (controller.signal.aborted) return;
      const normalized = normalizeDoc(value.document);
      setState({ ...value, document: normalized });
      setDocument(normalized);
      try {
        const draft = JSON.parse(sessionStorage.getItem(draftKey) || "null") as StoredWorkspaceDraft | null;
        if (draft?.document && !prepFieldsEqual(draft.document, value.document)) {
          const remoteWishlist = Array.isArray(value.document.wishlist) ? value.document.wishlist : [];
          const mergedDraftDoc = normalizeDoc({ ...draft.document, wishlist: remoteWishlist });
          const serverPrepUnchanged = Boolean(draft.basePrep && prepFieldsEqual(draft.basePrep, value.document));
          if (draft.revision === value.revision || serverPrepUnchanged) {
            setDocument(mergedDraftDoc); setNotice("已恢复此标签页尚未保存的草稿。");
          } else {
            setState({ ...value, revision: draft.revision, document: normalized }); setDocument(mergedDraftDoc);
            setError("已恢复旧草稿，但服务器有新版本。请先导出或复制草稿，再重新载入，避免覆盖其他页面的修改。");
          }
        }
      } catch { /* Browser storage is optional. */ }
    }).catch(cause => { if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "准备资料读取失败。"); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => { controller.abort(); active.current?.abort(); };
  }, [runId, reload, draftKey]);

  useEffect(() => {
    if (!state || loading) return;
    try {
      if (prepFieldsEqual(document, state.document)) {
        sessionStorage.removeItem(draftKey);
        return;
      }
      sessionStorage.setItem(
        draftKey,
        JSON.stringify({
          revision: state.revision,
          document,
          basePrep: prepSnapshot(state.document),
        }),
      );
    } catch { /* Saving to the server still works without browser storage. */ }
  }, [document, state, loading, draftKey]);
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => { event.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  const companions = document.companions ?? [];
  const effectivePaidBy = companions.includes(paidBy) ? paidBy : (companions[0] ?? "");
  const effectiveSplit = splitAmong.filter((name) => companions.includes(name));
  const settlements = computeSettlements(document.expenses, companions);

  const applySmartChecklist = () => {
    const generated = buildSmartChecklist(itinerary);
    const existing = new Set(document.tasks.map((item) => item.label.trim()));
    const fresh = generated
      .filter((label) => !existing.has(label.trim()))
      .slice(0, Math.max(0, 100 - document.tasks.length))
      .map((label) => ({ id: newId(), label, done: false }));
    if (fresh.length === 0) {
      setNotice("行程相关准备项均已在清单中。");
      return;
    }
    setDocument((current) => ({ ...current, tasks: [...current.tasks, ...fresh] }));
    setNotice(`已按行程智能生成 ${fresh.length} 条准备项，请点击「保存修改」。`);
  };

  const addCompanion = () => {
    const name = companionInput.trim().slice(0, 40);
    if (!name || companions.includes(name) || companions.length >= 20) return;
    const next = [...companions, name];
    setDocument((current) => ({ ...current, companions: next }));
    setCompanionInput("");
  };

  const save = async () => {
    if (!runId || !state || saving) return;
    const controller = new AbortController(); active.current = controller;
    setSaving(true); setError(""); setNotice("");
    try {
      const result = await api.putWorkspace(
        runId,
        { revision: state.revision, document },
        controller.signal,
      );
      if (!controller.signal.aborted) {
        const nextDoc = normalizeDoc(result.document);
        const nextState: WorkspaceState = {
          revision: result.revision,
          updated_at: result.updated_at ?? null,
          document: nextDoc,
        };
        setState(nextState); setDocument(nextDoc); setNotice("已保存到这份行程。");
        if (typeof window !== "undefined") {
          window.dispatchEvent(
            new CustomEvent("journey:workspace-synced", {
              detail: { runId, workspaceKey: draftScope, state: nextState },
            }),
          );
        }
      }
    } catch (cause) { if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "保存失败，当前修改仍保留。"); }
    finally { if (!controller.signal.aborted) setSaving(false); }
  };

  if (!runId) return <p className="panel-loading">保存行程后即可管理行前准备。</p>;
  if (loading) return <p className="panel-loading" role="status">正在载入行前准备…</p>;
  if (!state) return <div className="inspector-content"><p role="alert">{error}</p><button onClick={() => setReload(value => value + 1)}>重新载入</button></div>;
  const total = totalExpenses(document.expenses);
  const done = document.tasks.filter(item => item.done).length;
  return <div className="preparation-view inspector-content">
    <header className="preparation-heading"><div><h2>把出发前的事，安排妥当。</h2><p>清单、备注、同行人 AA 分摊与实际支出，和这份行程放在一起。</p></div><button className="prep-save" onClick={() => void save()} disabled={!dirty || saving}><Save size={16} />{saving ? "正在保存…" : dirty ? "保存修改" : "已保存"}</button></header>
    <div className="prep-feedback" role="status">{dirty ? "有未保存修改 · 草稿仅在此浏览器标签页保留" : state.updated_at ? `保存于 ${new Date(state.updated_at).toLocaleString("zh-CN")}` : "还没有保存的准备资料"}{notice && <span>{notice}</span>}<button className="prep-backup" onClick={() => { const url = URL.createObjectURL(new Blob([JSON.stringify(document, null, 2)], { type: "application/json;charset=utf-8" })); const link = window.document.createElement("a"); link.href = url; link.download = "trip-preparation.json"; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); }}>导出准备资料</button></div>
    {error && <p className="panel-error" role="alert">{error} <button onClick={() => { if (!dirty || window.confirm("重新载入会替换当前未保存修改。请先复制需要保留的内容。是否继续？")) { try { sessionStorage.removeItem(draftKey); } catch { /* Browser storage is optional. */ } setReload(value => value + 1); } }}>重新载入</button></p>}
    <fieldset disabled={saving} className="prep-fields"><div className="prep-columns">
      <ExpandableCard title="行前清单" subtitle={`${done} / ${document.tasks.length} 已完成`} defaultExpanded>
        <section aria-label="行前清单" className="prep-section">
          {itinerary && (
            <div className="prep-inline-actions">
              <button type="button" className="prep-smart-btn" disabled={document.tasks.length >= 100} onClick={applySmartChecklist}><Sparkles size={14} />按行程智能生成</button>
            </div>
          )}
          {document.tasks.length === 0 && <div className="prep-empty"><p>从证件、预约和交通确认开始，也可以根据本次天气和景点规则一键生成。</p>{itinerary && <button type="button" onClick={applySmartChecklist}>按当前行程智能生成</button>} <button type="button" onClick={() => setDocument(current => ({ ...current, tasks: preparationTemplate.map(label => ({ id: newId(), label, done: false })) }))}>加入基础清单</button></div>}
          <ul className="prep-checklist">{document.tasks.map(item => <li key={item.id}><label className={item.done ? "is-done" : ""}><input type="checkbox" checked={item.done} onChange={event => setDocument(current => ({ ...current, tasks: current.tasks.map(row => row.id === item.id ? { ...row, done: event.target.checked } : row) }))} /><span>{item.label}</span></label><button type="button" className="prep-remove" aria-label={`移除清单：${item.label}`} onClick={() => setDocument(current => ({ ...current, tasks: current.tasks.filter(row => row.id !== item.id) }))}><Trash2 size={15} /></button></li>)}</ul>
          <form className="prep-add" onSubmit={event => { event.preventDefault(); if (!task.trim() || document.tasks.length >= 100) return; setDocument(current => ({ ...current, tasks: [...current.tasks, { id: newId(), label: task.trim(), done: false }] })); setTask(""); }}><label className="sr-only" htmlFor="prep-task">新的待办</label><input id="prep-task" value={task} maxLength={180} placeholder="添加一件要做的事" onChange={event => setTask(event.target.value)} /><button disabled={!task.trim() || document.tasks.length >= 100}><Plus size={16} />添加</button></form>
        </section>
      </ExpandableCard>
      <ExpandableCard title="旅行备注" subtitle={`${document.notes.length} / 4000 字`} defaultExpanded>
        <section aria-label="旅行备注" className="prep-section"><label htmlFor="prep-notes">记下同伴偏好、集合安排或临时灵感</label><textarea id="prep-notes" rows={9} maxLength={4000} value={document.notes} onChange={event => setDocument(current => ({ ...current, notes: event.target.value }))} /><small>{document.notes.length} / 4000 · 备注不会发送给模型，不要填写密码或证件号码。</small></section>
      </ExpandableCard>
    </div>
    <ExpandableCard title="实际支出与 AA 分摊" subtitle={`${money(total)} · ${companions.length} 位同行人`} defaultExpanded>
    <section className="prep-section prep-expenses" aria-label="实际支出与AA分摊"><p className="prep-expense-hint">手动记录人民币支出，支持指定垫付人与参与分摊成员。</p>
      {budget !== null && <p className={total > Math.round(budget * 100) ? "text-red" : "prep-budget"}>{total > Math.round(budget * 100) ? "已超出预算 " : "距预算上限还有 "}{money(Math.abs(Math.round(budget * 100) - total))} · 未记录不代表没有花费</p>}
      <div className="prep-companions">
        <div className="prep-companions-head">
          <span><Users size={14} /> 同行成员（{companions.length} 人）</span>
          {companions.length === 0 && (itinerary?.travelers ?? 0) >= 2 && (
            <button
              type="button"
              className="prep-smart-btn"
              onClick={() => {
                const count = Math.min(itinerary?.travelers ?? 2, 10);
                setDocument((current) => ({
                  ...current,
                  companions: Array.from({ length: count }, (_, idx) => (idx === 0 ? "我" : `同行人${idx}`)),
                }));
              }}
            >
              按 {itinerary?.travelers} 人默认创建
            </button>
          )}
        </div>
        <div className="prep-companion-add">
          <input
            type="text"
            value={companionInput}
            maxLength={40}
            onChange={(event) => setCompanionInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.nativeEvent.isComposing || event.keyCode === 229) return;
              if (event.key === "Enter") {
                event.preventDefault();
                addCompanion();
              }
            }}
            placeholder="添加同行成员名称（至少 2 人开启 AA 分摊，如：我、小明）"
            aria-label="新增同行成员"
          />
          <button type="button" disabled={!companionInput.trim() || companions.length >= 20} onClick={addCompanion}>
            <Plus size={14} />
            添加成员
          </button>
        </div>
        {companions.length > 0 && (
          <div className="prep-companion-chips">
            {companions.map((name) => (
              <span key={name} className="prep-companion-chip">
                {name}
                <button
                  type="button"
                  aria-label={`移除成员 ${name}`}
                  onClick={() =>
                    setDocument((current) => ({
                      ...current,
                      companions: (current.companions ?? []).filter((item) => item !== name),
                    }))
                  }
                >
                  <X size={12} />
                </button>
              </span>
            ))}
          </div>
        )}
      </div>
      {document.expenses.length === 0 ? <p className="prep-muted">还没有实际支出。支付之后再记录，参考报价不会自动填入。</p> : <ul className="expense-list">{document.expenses.map(item => <li key={item.id}><span className="expense-category">{item.category}</span><span>{item.label}{companions.length >= 2 && (item.paid_by || item.split_among?.length) && <em className="expense-split-pill">{item.paid_by || companions[0]} 垫付 · {item.split_among?.length ? `${item.split_among.length}人分摊` : "全员分摊"}</em>}</span><strong>{money(item.amount_cents)}</strong><button className="prep-remove" aria-label={`删除支出：${item.label}`} onClick={() => { if (window.confirm(`删除“${item.label}”这笔支出？保存修改后生效。`)) setDocument(current => ({ ...current, expenses: current.expenses.filter(row => row.id !== item.id) })); }}><Trash2 size={15} /></button></li>)}</ul>}
      <form className="expense-form" onSubmit={event => { event.preventDefault(); const cents = amountInCents(amount); if (!cents || !expense.trim() || document.expenses.length >= 100) return; const chosenSplit = effectiveSplit.length ? effectiveSplit : companions; setDocument(current => ({ ...current, expenses: [...current.expenses, { id: newId(), label: expense.trim(), amount_cents: cents, category, ...(companions.length >= 2 ? { paid_by: effectivePaidBy, split_among: chosenSplit } : {}) }] })); setExpense(""); setAmount(""); }}>
        <label>支出项目<input value={expense} onChange={event => setExpense(event.target.value)} maxLength={120} required placeholder="例如：第一晚住宿" /></label><label>分类<select value={category} onChange={event => setCategory(event.target.value as Expense["category"])}>{["交通", "住宿", "餐饮", "门票", "其他"].map(label => <option key={label}>{label}</option>)}</select></label><label>金额（元）<input value={amount} onChange={event => setAmount(event.target.value)} inputMode="decimal" pattern="[0-9]+(\.[0-9]{1,2})?" required placeholder="0.00" /></label>
        {companions.length >= 2 && (
          <label>
            付款人
            <select value={effectivePaidBy} onChange={(event) => setPaidBy(event.target.value)}>
              {companions.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
        )}
        <button disabled={!expense.trim() || amountInCents(amount) === null || document.expenses.length >= 100}><Plus size={16} />记录支出</button>
      </form>
      {companions.length >= 2 && (
        <div className="prep-split-box">
          <span>参与本次分摊（不勾默认全员平摊）：</span>
          {companions.map((name) => {
            const activeCheck = effectiveSplit.length === 0 ? true : effectiveSplit.includes(name);
            return (
              <label key={name}>
                <input
                  type="checkbox"
                  checked={activeCheck}
                  onChange={(event) => {
                    const base = effectiveSplit.length ? effectiveSplit : [...companions];
                    const next = event.target.checked
                      ? [...new Set([...base, name])]
                      : base.filter((item) => item !== name);
                    setSplitAmong(next);
                  }}
                />
                <span>{name}</span>
              </label>
            );
          })}
        </div>
      )}
      {settlements.perMember.length > 0 && document.expenses.length > 0 && (
        <div className="prep-settlement-card" aria-label="AA 结算单">
          <strong>AA 结算汇总</strong>
          <div className="prep-settlement-members">
            {settlements.perMember.map((m) => (
              <span key={m.name}>
                {m.name}：已付 {money(m.paidCents)} / 应付 {money(m.shareCents)}（{m.netCents >= 0 ? `应收 ${money(m.netCents)}` : `待付 ${money(-m.netCents)}`}）
              </span>
            ))}
          </div>
          <div className="prep-settlement-transfers">
            {settlements.transfers.length === 0 ? (
              <span>当前账目已结清，无需互相转账。</span>
            ) : (
              settlements.transfers.map((t, idx) => (
                <span key={`${t.from}-${t.to}-${idx}`}>
                  {t.from} → {t.to} 应转 {money(t.amountCents)}
                </span>
              ))
            )}
          </div>
        </div>
      )}
    </section></ExpandableCard></fieldset><p className="prep-storage-note"><Check size={14} />保存后存放在后端电脑，打开同一份行程即可读取；不同规划版本的准备资料分别保存。</p>
  </div>;
}
