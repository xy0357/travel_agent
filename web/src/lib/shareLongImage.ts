import type { Itinerary, TravelDay, TravelItem, TransportLeg } from "../types";

export type ShareScope = "all" | number;

interface ShareCardItem {
  time: string;
  title: string;
  subtitle: string;
  kind: string;
  fixed: boolean;
}

interface ShareCardDay {
  index: number;
  label: string;
  date: string;
  weatherSummary: string;
  items: ShareCardItem[];
}

interface ShareTransportRow {
  badge: string;
  title: string;
  detail: string;
}

interface ShareImageModel {
  title: string;
  subtitle: string;
  scopeLabel: string;
  metrics: Array<{ label: string; value: string }>;
  transports: ShareTransportRow[];
  days: ShareCardDay[];
  tips: string[];
  footerNote: string;
}

const SHARE_IMAGE_WIDTH = 750;
const CARD_PADDING = 28;
const INNER_CARD_PAD = 20;
const LINE_HEIGHT = 26;

function charUnits(ch: string): number {
  const code = ch.charCodeAt(0);
  if (code > 0x2e7f || ch === "—" || ch === "–") return 2;
  return 1;
}

/**
 * Wrap ``text`` deterministically using half-width visual units (CJK/fullwidth = 2, ASCII = 1).
 * Keeps tests and headless environments independent of DOM canvas measurement APIs.
 */
export function wrapShareText(text: string, maxHalfUnits: number): string[] {
  const clean = String(text ?? "").replace(/\r\n/g, "\n").trim();
  if (!clean) return [];
  const cap = Math.max(4, Math.floor(maxHalfUnits));
  const lines: string[] = [];

  for (const para of clean.split("\n")) {
    const trimmed = para.trim();
    if (!trimmed) continue;
    let current = "";
    let units = 0;
    for (const ch of trimmed) {
      const w = charUnits(ch);
      if (units + w > cap && current.length > 0) {
        lines.push(current.trimEnd());
        current = ch === " " ? "" : ch;
        units = ch === " " ? 0 : w;
      } else {
        current += ch;
        units += w;
      }
    }
    if (current.trim().length > 0) {
      lines.push(current.trimEnd());
    }
  }
  return lines;
}

function formatTransportBadge(leg: TransportLeg): string {
  const mode = String(leg.mode || "").toLowerCase();
  const sum = String(leg.detail || "");
  if (mode.includes("flight") || mode.includes("plane") || /航班|机场|飞/.test(sum + leg.mode)) return "航班";
  if (mode.includes("rail") || mode.includes("train") || /高铁|动车|铁路|[GDKTZCS]\d{1,5}/.test(sum + leg.mode)) {
    return "高铁";
  }
  return "接驳";
}

function formatItemTime(item: TravelItem): string {
  const start = item.start?.trim() || "";
  const end = item.end?.trim() || "";
  if (start && end) return `${start}-${end}`;
  if (start) return start;
  return item.fixedTime ? "固定时段" : "灵活安排";
}

function formatDayWeather(day: TravelDay): string {
  const parts = [day.weather?.trim(), day.temperature?.trim()].filter(Boolean);
  return parts.join(" · ");
}

export function buildShareImageModel(itinerary: Itinerary, scope: ShareScope = "all"): ShareImageModel {
  const totalDays = itinerary.days?.length ?? 0;
  const isSingle = typeof scope === "number" && scope >= 0 && scope < totalDays;
  const selectedDays = isSingle ? [itinerary.days[scope]] : itinerary.days ?? [];
  const dayOffset = isSingle ? scope : 0;

  const title =
    itinerary.title?.trim() ||
    (itinerary.destination ? `${itinerary.destination}旅行行程单` : "旅行行程单");

  const subParts = [
    itinerary.destination?.trim(),
    itinerary.dateRange?.trim(),
    itinerary.travelers ? `${itinerary.travelers}人同行` : "",
  ].filter(Boolean);
  const subtitle = subParts.join(" · ") || "实时协同规划";

  const scopeLabel = isSingle ? `第 ${scope + 1} 天行程卡片` : `全程 ${totalDays} 天总览`;

  const costText =
    itinerary.estimatedCost && itinerary.estimatedCost > 0
      ? `¥${Math.round(itinerary.estimatedCost)}`
      : itinerary.budget && itinerary.budget > 0
        ? `¥${Math.round(itinerary.budget)}`
        : "按需";

  const filteredTransports = (itinerary.transport ?? []).filter((leg) => {
    if (!isSingle) return true;
    return leg.dayIndex === undefined || leg.dayIndex === null || leg.dayIndex === scope;
  });

  const transports: ShareTransportRow[] = filteredTransports.slice(0, 4).map((leg) => {
    const route =
      leg.from && leg.to
        ? `${leg.from} → ${leg.to}`
        : leg.from || leg.to || "城际/接驳段";
    const detailParts = [leg.availableWindow?.trim(), leg.duration?.trim(), leg.detail?.trim()].filter(Boolean);
    return {
      badge: formatTransportBadge(leg),
      title: route,
      detail: detailParts.join(" · ") || "按时刻表出行",
    };
  });

  const days: ShareCardDay[] = selectedDays.map((day, idx) => {
    const absIdx = dayOffset + idx;
    return {
      index: absIdx,
      label: day.label?.trim() || `第 ${absIdx + 1} 天`,
      date: day.date?.trim() || "",
      weatherSummary: formatDayWeather(day),
      items: (day.items ?? []).map((item) => ({
        time: formatItemTime(item),
        title: item.title?.trim() || "行程安排",
        subtitle: item.location?.trim() || item.description?.trim() || "",
        kind: item.kind || "activity",
        fixed: Boolean(item.fixedTime || item.kind === "rail" || item.kind === "flight"),
      })),
    };
  });

  const itemTotal = days.reduce((acc, d) => acc + d.items.length, 0);
  const metrics = [
    { label: isSingle ? "当日日程" : "行程天数", value: isSingle ? `${itemTotal}项` : `${totalDays}天` },
    { label: "预算参考", value: costText },
    { label: "核心交通", value: `${transports.length}段` },
  ];

  const tips = (itinerary.unconfirmed ?? [])
    .map((entry) => String(entry || "").trim())
    .filter(Boolean)
    .slice(0, 4);

  return {
    title,
    subtitle,
    scopeLabel,
    metrics,
    transports,
    days,
    tips,
    footerNote: "Generated by Travel Agent · 发群前请核对 12306/航司最新时刻",
  };
}

function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function kindDotColor(kind: string, fixed: boolean): string {
  const k = kind.toLowerCase();
  if (k === "rail" || k === "flight" || k === "transport") return "#2563EB";
  if (k === "meal" || k === "food" || k === "dining") return "#D97706";
  if (k === "stay" || k === "hotel" || k === "lodging") return "#7C3AED";
  if (fixed) return "#0D9488";
  return "#07C160";
}

function paintOrMeasureShareModel(
  model: ShareImageModel,
  ctx: CanvasRenderingContext2D | null,
  measuredHeight?: number,
): { width: number; height: number } {
  const W = SHARE_IMAGE_WIDTH;
  const contentW = W - CARD_PADDING * 2;
  const fontFamily = '"PingFang SC", "Microsoft YaHei", "Noto Sans SC", system-ui, sans-serif';

  // Header band geometry
  const titleLines = wrapShareText(model.title, 34).slice(0, 2);
  const subLines = wrapShareText(model.subtitle, 48).slice(0, 2);
  const headerHeight = 82 + titleLines.length * 36 + subLines.length * 24 + 78;

  if (ctx) {
    // Page background (WeChat minimalist light gray)
    const fillHeight = measuredHeight ?? (ctx.canvas ? ctx.canvas.height : 0);
    ctx.fillStyle = "#EDEDED";
    ctx.fillRect(0, 0, W, fillHeight);

    // Header gradient card background
    const grad = ctx.createLinearGradient(0, 0, W, headerHeight);
    grad.addColorStop(0, "#1E293B");
    grad.addColorStop(1, "#0F172A");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, headerHeight);

    // Top WeChat-green pill badge
    roundRectPath(ctx, CARD_PADDING, 24, 152, 28, 14);
    ctx.fillStyle = "rgba(7, 193, 96, 0.22)";
    ctx.fill();
    ctx.strokeStyle = "rgba(7, 193, 96, 0.55)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = "#4ADE80";
    ctx.font = `600 13px ${fontFamily}`;
    ctx.textBaseline = "middle";
    ctx.fillText(model.scopeLabel, CARD_PADDING + 14, 38);

    // Title & subtitle
    let hy = 72;
    ctx.fillStyle = "#FFFFFF";
    ctx.font = `700 28px ${fontFamily}`;
    for (const line of titleLines) {
      ctx.fillText(line, CARD_PADDING, hy + 14);
      hy += 36;
    }
    hy += 4;
    ctx.fillStyle = "rgba(226, 232, 240, 0.88)";
    ctx.font = `400 15px ${fontFamily}`;
    for (const line of subLines) {
      ctx.fillText(line, CARD_PADDING, hy + 10);
      hy += 24;
    }

    // 3 metrics strip inside header
    const pillW = (contentW - 20) / 3;
    const pillY = headerHeight - 64;
    model.metrics.forEach((metric, idx) => {
      const px = CARD_PADDING + idx * (pillW + 10);
      roundRectPath(ctx, px, pillY, pillW, 46, 10);
      ctx.fillStyle = "rgba(255, 255, 255, 0.08)";
      ctx.fill();
      ctx.fillStyle = "rgba(203, 213, 225, 0.85)";
      ctx.font = `400 12px ${fontFamily}`;
      ctx.fillText(metric.label, px + 12, pillY + 15);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = `700 16px ${fontFamily}`;
      ctx.fillText(metric.value, px + 12, pillY + 34);
    });
  }

  let y = headerHeight + 18;

  // Transport card
  if (model.transports.length > 0) {
    const rowBlocks = model.transports.map((row) => ({
      row,
      detailLines: wrapShareText(row.detail, 52).slice(0, 2),
    }));
    const cardH =
      52 +
      rowBlocks.reduce((sum, blk) => sum + 28 + blk.detailLines.length * 20 + 10, 0) +
      10;

    if (ctx) {
      roundRectPath(ctx, CARD_PADDING, y, contentW, cardH, 14);
      ctx.fillStyle = "#FFFFFF";
      ctx.fill();
      ctx.strokeStyle = "#E2E8F0";
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = "#0F172A";
      ctx.font = `700 16px ${fontFamily}`;
      ctx.fillText("交通与城际方案", CARD_PADDING + INNER_CARD_PAD, y + 28);

      let ry = y + 54;
      for (const blk of rowBlocks) {
        roundRectPath(ctx, CARD_PADDING + INNER_CARD_PAD, ry - 9, 44, 22, 6);
        ctx.fillStyle = blk.row.badge === "高铁" ? "#DBEAFE" : blk.row.badge === "航班" ? "#E0E7FF" : "#DCFCE7";
        ctx.fill();
        ctx.fillStyle = blk.row.badge === "高铁" ? "#1D4ED8" : blk.row.badge === "航班" ? "#4338CA" : "#15803D";
        ctx.font = `600 12px ${fontFamily}`;
        ctx.fillText(blk.row.badge, CARD_PADDING + INNER_CARD_PAD + 10, ry + 2);

        ctx.fillStyle = "#1E293B";
        ctx.font = `600 15px ${fontFamily}`;
        ctx.fillText(blk.row.title, CARD_PADDING + INNER_CARD_PAD + 54, ry + 2);
        ry += 26;

        ctx.fillStyle = "#64748B";
        ctx.font = `400 13px ${fontFamily}`;
        for (const dl of blk.detailLines) {
          ctx.fillText(dl, CARD_PADDING + INNER_CARD_PAD + 54, ry);
          ry += 20;
        }
        ry += 10;
      }
    }
    y += cardH + 16;
  }

  // Day cards
  for (const day of model.days) {
    const itemLayouts = day.items.map((item) => {
      const titleWrap = wrapShareText(item.title, 44).slice(0, 2);
      const subWrap = item.subtitle ? wrapShareText(item.subtitle, 50).slice(0, 2) : [];
      const h = 24 + titleWrap.length * 24 + subWrap.length * 20 + 14;
      return { item, titleWrap, subWrap, h };
    });

    const cardH =
      62 + (itemLayouts.length > 0 ? itemLayouts.reduce((s, x) => s + x.h, 0) : 36) + 12;

    if (ctx) {
      roundRectPath(ctx, CARD_PADDING, y, contentW, cardH, 14);
      ctx.fillStyle = "#FFFFFF";
      ctx.fill();
      ctx.strokeStyle = "#E2E8F0";
      ctx.lineWidth = 1;
      ctx.stroke();

      // Day header stripe
      ctx.fillStyle = "#07C160";
      roundRectPath(ctx, CARD_PADDING + INNER_CARD_PAD, y + 20, 6, 22, 3);
      ctx.fill();

      let weatherWidth = 0;
      if (day.weatherSummary) {
        ctx.fillStyle = "#64748B";
        ctx.font = `400 13px ${fontFamily}`;
        weatherWidth = ctx.measureText(day.weatherSummary).width;
        ctx.fillText(
          day.weatherSummary,
          CARD_PADDING + contentW - INNER_CARD_PAD - weatherWidth,
          y + 31,
        );
      }

      ctx.fillStyle = "#0F172A";
      ctx.font = `700 18px ${fontFamily}`;
      const rawDayTitle = day.date ? `${day.label} · ${day.date}` : day.label;
      const maxTitleWidth = Math.max(
        120,
        contentW - INNER_CARD_PAD * 2 - 14 - (weatherWidth > 0 ? weatherWidth + 14 : 0),
      );
      let dayTitle = rawDayTitle;
      if (ctx.measureText(dayTitle).width > maxTitleWidth) {
        while (dayTitle.length > 1 && ctx.measureText(`${dayTitle}…`).width > maxTitleWidth) {
          dayTitle = dayTitle.slice(0, -1);
        }
        dayTitle = `${dayTitle}…`;
      }
      ctx.fillText(dayTitle, CARD_PADDING + INNER_CARD_PAD + 14, y + 31);

      // Subtle divider
      ctx.strokeStyle = "#F1F5F9";
      ctx.beginPath();
      ctx.moveTo(CARD_PADDING + INNER_CARD_PAD, y + 52);
      ctx.lineTo(CARD_PADDING + contentW - INNER_CARD_PAD, y + 52);
      ctx.stroke();

      let iy = y + 66;
      const trackX = CARD_PADDING + INNER_CARD_PAD + 8;

      if (itemLayouts.length === 0) {
        ctx.fillStyle = "#94A3B8";
        ctx.font = `400 14px ${fontFamily}`;
        ctx.fillText("当日自由活动 / 暂无细分时间点", CARD_PADDING + INNER_CARD_PAD, iy + 12);
      } else {
        itemLayouts.forEach((entry, idx) => {
          const isLast = idx === itemLayouts.length - 1;
          if (!isLast) {
            ctx.strokeStyle = "#E2E8F0";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(trackX, iy + 10);
            ctx.lineTo(trackX, iy + entry.h + 4);
            ctx.stroke();
          }

          ctx.fillStyle = kindDotColor(entry.item.kind, entry.item.fixed);
          ctx.beginPath();
          ctx.arc(trackX, iy + 8, 5, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = "#0F766E";
          ctx.font = `600 13px ${fontFamily}`;
          const timeText = entry.item.fixed ? `${entry.item.time} · 已锁定` : entry.item.time;
          ctx.fillText(timeText, trackX + 18, iy + 8);
          iy += 24;

          ctx.fillStyle = "#1E293B";
          ctx.font = `600 16px ${fontFamily}`;
          for (const tl of entry.titleWrap) {
            ctx.fillText(tl, trackX + 18, iy + 6);
            iy += 24;
          }

          if (entry.subWrap.length > 0) {
            ctx.fillStyle = "#64748B";
            ctx.font = `400 13px ${fontFamily}`;
            for (const sl of entry.subWrap) {
              ctx.fillText(sl, trackX + 18, iy + 4);
              iy += 20;
            }
          }
          iy += 14;
        });
      }
    }

    y += cardH + 16;
  }

  // Tips / Reminders card
  if (model.tips.length > 0) {
    const tipBlocks = model.tips.map((t) => wrapShareText(`• ${t}`, 58).slice(0, 3));
    const tipsH =
      52 + tipBlocks.reduce((sum, lines) => sum + lines.length * LINE_HEIGHT + 6, 0) + 10;

    if (ctx) {
      roundRectPath(ctx, CARD_PADDING, y, contentW, tipsH, 14);
      ctx.fillStyle = "#FFFBEB";
      ctx.fill();
      ctx.strokeStyle = "#FDE68A";
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = "#92400E";
      ctx.font = `700 15px ${fontFamily}`;
      ctx.fillText("出行提醒与待确认", CARD_PADDING + INNER_CARD_PAD, y + 28);

      let ty = y + 54;
      ctx.fillStyle = "#78350F";
      ctx.font = `400 13px ${fontFamily}`;
      for (const lines of tipBlocks) {
        for (const line of lines) {
          ctx.fillText(line, CARD_PADDING + INNER_CARD_PAD, ty);
          ty += LINE_HEIGHT;
        }
        ty += 6;
      }
    }
    y += tipsH + 16;
  }

  // Footer
  const footerH = 44;
  if (ctx) {
    ctx.fillStyle = "#64748B";
    ctx.font = `400 12px ${fontFamily}`;
    const fw = ctx.measureText(model.footerNote).width;
    ctx.fillText(model.footerNote, Math.max(CARD_PADDING, (W - fw) / 2), y + 16);
  }
  y += footerH;

  return { width: W, height: y };
}

export function drawShareLongImage(
  canvas: HTMLCanvasElement,
  itinerary: Itinerary,
  scope: ShareScope = "all",
): ShareImageModel {
  const model = buildShareImageModel(itinerary, scope);
  const { width, height } = paintOrMeasureShareModel(model, null);
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    paintOrMeasureShareModel(model, ctx, height);
  }
  return model;
}

export async function renderShareLongImageBlob(
  itinerary: Itinerary,
  scope: ShareScope = "all",
): Promise<Blob> {
  const canvas = document.createElement("canvas");
  drawShareLongImage(canvas, itinerary, scope);
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) {
        resolve(blob);
      } else {
        reject(new Error("无法生成 PNG 长图"));
      }
    }, "image/png");
  });
}
