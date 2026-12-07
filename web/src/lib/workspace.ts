import { detectCurrencyForDestination } from "./currency.ts";
import type { Itinerary } from "../types";

interface PrepTask { id: string; label: string; done: boolean }
export interface Expense {
  id: string;
  label: string;
  amount_cents: number;
  category: "交通" | "住宿" | "餐饮" | "门票" | "其他";
  paid_by?: string;
  split_among?: string[];
}
export type WishlistCategory = "sight" | "food" | "other";
export interface WishlistItem {
  id: string;
  name: string;
  category: WishlistCategory;
  source_persona?: string;
  note?: string;
}
export interface WorkspaceDocument {
  tasks: PrepTask[];
  notes: string;
  expenses: Expense[];
  companions?: string[];
  wishlist?: WishlistItem[];
}
export interface WorkspaceState { revision: number; updated_at: string | null; document: WorkspaceDocument }

const DRAG_MIME = "application/x-travel-drag";

type DragPayload =
  | { kind: "itinerary-item"; dayIndex: number; itemIndex: number; title: string }
  | { kind: "wishlist-item"; item: WishlistItem };

export function inferWishlistCategory(label: string, hint = ""): WishlistCategory {
  const combined = `${label} ${hint}`;
  if (/餐|饭|面|茶|酒楼|菜馆|食府|小吃|火锅|烧烤|咖啡|甜品|拉面|生煎|早茶|美食/.test(combined)) {
    return "food";
  }
  return "sight";
}

export function buildWishlistAddPrompt(
  item: Pick<WishlistItem, "name" | "category">,
  dayIndex: number | null,
): string {
  const name = item.name.trim();
  const dayPrefix = dayIndex !== null && dayIndex >= 0 ? `第${dayIndex + 1}天` : "";
  if (item.category === "food") {
    return `@本地模型 ${dayPrefix}把「${name}」加入行程，作为餐饮美食安排`;
  }
  return `@本地模型 ${dayPrefix}把「${name}」加入行程`;
}

export function buildReorderPrompt(
  dayIndex: number,
  draggedTitle: string,
  targetTitle: string,
  position: "before" | "after" = "before",
): string {
  return `@本地模型 第${dayIndex + 1}天调整顺序：把「${draggedTitle.trim()}」移到「${targetTitle.trim()}」${position === "before" ? "前面" : "后面"}`;
}

export function buildCrossDayMovePrompt(
  fromDayIndex: number,
  title: string,
  toDayIndex: number,
): string {
  return `@本地模型 把第${fromDayIndex + 1}天的「${title.trim()}」移到第${toDayIndex + 1}天`;
}

export function serializeDragPayload(payload: DragPayload): string {
  return JSON.stringify(payload);
}

let currentActiveDrag: DragPayload | null = null;

export function setActiveDrag(payload: DragPayload | null): void {
  currentActiveDrag = payload;
}

export function getActiveDrag(): DragPayload | null {
  return currentActiveDrag;
}

export function startNativeDrag(
  event: { dataTransfer: DataTransfer | null },
  payload: DragPayload,
): void {
  setActiveDrag(payload);
  if (!event.dataTransfer) return;
  const serialized = serializeDragPayload(payload);
  try {
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData(DRAG_MIME, serialized);
    event.dataTransfer.setData("text/plain", serialized);
  } catch {
    /* Synthetic test events may expose a read-only DataTransfer. */
  }
}

export function readDroppedDrag(
  event: { dataTransfer: DataTransfer | null },
): DragPayload | null {
  const fromCustom = event.dataTransfer ? parseDragPayload(event.dataTransfer.getData(DRAG_MIME)) : null;
  if (fromCustom) return fromCustom;
  const fromText = event.dataTransfer ? parseDragPayload(event.dataTransfer.getData("text/plain")) : null;
  if (fromText) return fromText;
  return getActiveDrag();
}

export function parseDragPayload(raw: string | null | undefined): DragPayload | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<DragPayload>;
    if (
      parsed &&
      parsed.kind === "itinerary-item" &&
      typeof parsed.dayIndex === "number" &&
      typeof parsed.itemIndex === "number" &&
      typeof parsed.title === "string" &&
      parsed.title.trim()
    ) {
      return {
        kind: "itinerary-item",
        dayIndex: parsed.dayIndex,
        itemIndex: parsed.itemIndex,
        title: parsed.title,
      };
    }
    if (
      parsed &&
      parsed.kind === "wishlist-item" &&
      parsed.item &&
      typeof parsed.item.id === "string" &&
      typeof parsed.item.name === "string" &&
      parsed.item.name.trim()
    ) {
      return {
        kind: "wishlist-item",
        item: {
          id: parsed.item.id,
          name: parsed.item.name,
          category: parsed.item.category === "food" || parsed.item.category === "other" ? parsed.item.category : "sight",
          source_persona: parsed.item.source_persona ?? "",
          note: parsed.item.note ?? "",
        },
      };
    }
  } catch {
    return null;
  }
  return null;
}

export function amountInCents(value: string): number | null {
  if (!/^\d{1,7}(\.\d{1,2})?$/.test(value)) return null;
  const [whole, fraction = ""] = value.split(".");
  const cents = Number(whole) * 100 + Number(fraction.padEnd(2, "0"));
  return cents > 0 && cents <= 100_000_000 ? cents : null;
}

export function totalExpenses(expenses: Expense[]): number {
  return expenses.reduce((sum, expense) => sum + expense.amount_cents, 0);
}

export const preparationTemplate = ["核对身份证件与出行日期", "确认往返班次及车站 / 机场", "核对住宿地址与取消政策", "确认景点预约及开放时间", "出发前复查天气与交通", "准备常用药、充电器与随身物品"];

export function buildSmartChecklist(itinerary: Itinerary | null): string[] {
  if (!itinerary) return [...preparationTemplate];
  const overseasCurrency = detectCurrencyForDestination(itinerary.destination);
  const tasks: string[] = [
    overseasCurrency ? overseasCurrency.docTip : "核对身份证件与出行日期",
  ];
  if (overseasCurrency) {
    tasks.push(
      overseasCurrency.adapterTip,
      "办理境外流量卡 / eSIM 或开通国际漫游",
      `准备少量${overseasCurrency.name}（${overseasCurrency.code}）现金及支持境外支付的信用卡/移动支付`,
    );
  }
  const weathers = itinerary.days.map((day) => day.weather ?? "").join(" ");
  if (/雨|雪|雷|暴雨|阵雨|台风|冰雹/.test(weathers)) {
    tasks.push("携带雨具与防水鞋（行程中有降雨预报）");
  }
  const temps = itinerary.days
    .flatMap((day) => (day.temperature ?? "").match(/-?\d+(?:\.\d+)?/g) ?? [])
    .map(Number)
    .filter((value) => Number.isFinite(value));
  if (temps.some((value) => value >= 30)) {
    tasks.push("准备防晒用品、遮阳帽与便携水杯");
  }
  if (temps.some((value) => value <= 5)) {
    tasks.push("准备保暖外套与防风衣物");
  }
  const modes = itinerary.transport.map((leg) => `${leg.mode} ${leg.detail}`).join(" ");
  if (/高铁|动车|铁路|火车|rail/i.test(modes)) {
    tasks.push("核对高铁/火车班次、检票口与出发车站");
  }
  if (/飞机|航班|flight/i.test(modes)) {
    tasks.push("提前确认值机时间与随身行李额");
  }
  for (const rule of (itinerary.attractionRules ?? []).slice(0, 6)) {
    if (rule.name?.trim()) {
      tasks.push(`提前预约并确认开放时间：${rule.name.trim()}`);
    }
  }
  const hasLodging =
    itinerary.days.length >= 2 ||
    itinerary.days.some((day) =>
      day.items.some((item) => /酒店|民宿|入住|住宿/.test(`${item.title} ${item.kind ?? ""}`)),
    ) ||
    itinerary.budgetBreakdown.some((row) => /住宿|酒店|民宿/.test(row.label));
  if (hasLodging) {
    tasks.push("核对住宿地址、入住时间与取消政策");
  }
  tasks.push("出发前复查天气与交通", "准备常用药、充电器与充电宝");
  return [...new Set(tasks)];
}

interface SettlementMember {
  name: string;
  paidCents: number;
  shareCents: number;
  netCents: number;
}

interface SettlementTransfer {
  from: string;
  to: string;
  amountCents: number;
}

export function computeSettlements(
  expenses: Expense[],
  companions: string[],
): { perMember: SettlementMember[]; transfers: SettlementTransfer[] } {
  const members = [...new Set(companions.map((name) => name.trim()).filter(Boolean))];
  if (members.length < 2) return { perMember: [], transfers: [] };
  const memberSet = new Set(members);
  const paid = new Map<string, number>(members.map((name) => [name, 0]));
  const share = new Map<string, number>(members.map((name) => [name, 0]));

  for (const expense of expenses) {
    const amount = Number.isInteger(expense.amount_cents) ? expense.amount_cents : Math.round(expense.amount_cents);
    if (amount <= 0) continue;
    const rawPayer = expense.paid_by?.trim() ?? "";
    const payer = memberSet.has(rawPayer) ? rawPayer : members[0];
    const requestedSplit = (expense.split_among ?? [])
      .map((name) => name.trim())
      .filter((name, idx, arr) => memberSet.has(name) && arr.indexOf(name) === idx);
    const participants = requestedSplit.length ? requestedSplit : members;
    paid.set(payer, (paid.get(payer) ?? 0) + amount);
    const base = Math.floor(amount / participants.length);
    const remainder = amount % participants.length;
    participants.forEach((member, index) => {
      share.set(member, (share.get(member) ?? 0) + base + (index < remainder ? 1 : 0));
    });
  }

  const perMember: SettlementMember[] = members.map((name) => {
    const paidCents = paid.get(name) ?? 0;
    const shareCents = share.get(name) ?? 0;
    return { name, paidCents, shareCents, netCents: paidCents - shareCents };
  });

  const debtors = perMember
    .filter((entry) => entry.netCents < 0)
    .map((entry) => ({ name: entry.name, left: -entry.netCents }))
    .sort((a, b) => b.left - a.left);
  const creditors = perMember
    .filter((entry) => entry.netCents > 0)
    .map((entry) => ({ name: entry.name, left: entry.netCents }))
    .sort((a, b) => b.left - a.left);

  const transfers: SettlementTransfer[] = [];
  let di = 0;
  let ci = 0;
  while (di < debtors.length && ci < creditors.length) {
    const transferCents = Math.min(debtors[di].left, creditors[ci].left);
    if (transferCents > 0) {
      transfers.push({ from: debtors[di].name, to: creditors[ci].name, amountCents: transferCents });
      debtors[di].left -= transferCents;
      creditors[ci].left -= transferCents;
    }
    if (debtors[di].left === 0) di += 1;
    if (creditors[ci].left === 0) ci += 1;
  }
  return { perMember, transfers };
}
