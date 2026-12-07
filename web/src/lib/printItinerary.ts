import type { Itinerary } from "../types";

const escapeHtml = (value: unknown): string => String(value ?? "")
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  .replace(/\"/g, "&quot;").replace(/'/g, "&#39;");

const cleanInspirationUrl = (value: string): string => {
  try {
    const parsed = new URL(value);
    const host = parsed.hostname.toLowerCase();
    if (parsed.protocol !== "https:" || parsed.username || parsed.password || parsed.port ||
      !["xiaohongshu.com", "xhslink.com"].some((domain) => host === domain || host.endsWith(`.${domain}`))) return "";
    const path = parsed.pathname.replace(/\/+$/, "") || "/";
    return path === "/" ? "" : `https://${host}${path}`;
  } catch {
    return "";
  }
};

export function openItineraryPrintView(itinerary: Itinerary): boolean {
  const printWindow = window.open("", "_blank");
  if (!printWindow) return false;
  printWindow.opener = null;
  const days = itinerary.days.map((day, index) => `<section><h2>第 ${index + 1} 天 · ${escapeHtml(day.date || day.label)}</h2><p>${escapeHtml(day.weather)} ${escapeHtml(day.temperature)}</p><table><thead><tr><th>时间</th><th>安排</th><th>地点</th><th>说明</th></tr></thead><tbody>${day.items.map((item) => `<tr><td>${escapeHtml(item.start ? `${item.start}${item.end ? `–${item.end}` : ""}` : "待定")}</td><td>${escapeHtml(item.title)}</td><td>${escapeHtml(item.location)}${item.navigationUrl?.startsWith("https://uri.amap.com/") ? `<br><a href="${escapeHtml(item.navigationUrl)}">高德地点</a>` : ""}</td><td>${escapeHtml(item.description)}</td></tr>`).join("")}</tbody></table></section>`).join("");
  const transport = itinerary.transport.map((leg) => {
    const alternatives = leg.alternatives?.length
      ? `<div><strong>备选方案（按所示起终点选择）</strong><ul>${leg.alternatives.map((option) => `<li>${escapeHtml(option.routeName || option.mode)}：${escapeHtml(option.from)} → ${escapeHtml(option.to)}${option.duration ? `，${escapeHtml(option.duration)}` : ""}${option.cost === undefined ? "" : `，参考 ¥${escapeHtml(option.cost)}`}；${escapeHtml(option.instruction)}（${escapeHtml(option.source.label)}）</li>`).join("")}</ul></div>`
      : "";
    return `<tr><td>${escapeHtml(leg.from)} → ${escapeHtml(leg.to)}</td><td>${escapeHtml(leg.mode)}</td><td>${escapeHtml(leg.duration)}</td><td>${escapeHtml(leg.detail)}${alternatives}</td></tr>`;
  }).join("");
  const manual = (itinerary.manualTransfers ?? []).map(leg => `<tr><td>${escapeHtml(leg.from)} → ${escapeHtml(leg.to)}</td><td>自行安排</td><td>耗时待确认</td><td>${escapeHtml(leg.date)}；推荐 ${escapeHtml(leg.recommendedMode)}（建议）；${leg.arrivalDeadline ? `到达截止 ${escapeHtml(leg.arrivalDeadline)}；` : "到达时限待确认；"}${escapeHtml(leg.message)}</td></tr>`).join("");
  const budget = itinerary.budgetBreakdown.map((item) => `<li>${escapeHtml(item.label)}：${item.value === null ? "金额待确认" : `¥${escapeHtml(item.value)}`}（${item.provenanceStatus === "verified" ? "已核验报价" : item.provenanceStatus === "planning_estimate" ? "规划估算" : item.provenanceStatus === "user_provided" ? "用户提供，非核验报价" : "来源待确认"}）${item.calculation ? `<p>计算：${escapeHtml(item.calculation)}</p>` : ""}${item.basis ? `<p>依据：${escapeHtml(item.basis)}</p>` : ""}<p>${escapeHtml(item.provenanceMessage || "来源与计算依据待补充。")}</p>${item.sources?.map(source => `<p>${escapeHtml(source.label)} ${escapeHtml(source.fetchedAt)}</p>`).join("") || ""}</li>`).join("");
  const sources = itinerary.sources.map((source) => `<li>${escapeHtml(source.label)}：${escapeHtml(source.detail || source.kind)}${source.confidence === undefined ? "" : `（${Math.round(source.confidence * 100)}%）`}</li>`).join("");
  const inspirations = (itinerary.inspirationRefs ?? []).flatMap((reference) => {
    const url = cleanInspirationUrl(reference.url);
    return url ? [`<li><a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(reference.title)}</a></li>`] : [];
  }).join("");
  const inspirationSection = inspirations
    ? `<h2>攻略灵感</h2><p>攻略灵感，仅供参考</p><ul>${inspirations}</ul>`
    : "";
  const html = `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>${escapeHtml(itinerary.destination)} 行程路书</title><style>body{font:15px/1.7 "Microsoft YaHei",sans-serif;color:#213247;max-width:960px;margin:32px auto;padding:0 24px}h1{font-size:28px}h2{margin:28px 0 8px;color:#2457a6;border-bottom:1px solid #dbe3ec;padding-bottom:6px}.meta{color:#53687c}table{width:100%;border-collapse:collapse;margin:12px 0 24px}th,td{text-align:left;vertical-align:top;border:1px solid #d7e0e9;padding:7px 9px}th{background:#f0f5fa}.actions{position:sticky;top:0;padding:10px;background:#fff;border-bottom:1px solid #ddd}button{padding:8px 16px;border:0;border-radius:7px;background:#2765c9;color:#fff;font:inherit;cursor:pointer}@media print{body{margin:0 auto;padding:0 12mm}.actions{display:none}section{break-inside:avoid}h2{break-after:avoid}table{font-size:12px}}</style><div class="actions"><button onclick="window.print()">打印 / 另存为 PDF</button></div><h1>${escapeHtml(itinerary.destination)} · ${escapeHtml(itinerary.title)}</h1><p class="meta">${escapeHtml(itinerary.dateRange)} · ${itinerary.travelers === null ? "人数待确认" : `${escapeHtml(itinerary.travelers)} 位旅行者`}</p><p>${escapeHtml(itinerary.summary)}</p><h2>交通</h2><table><thead><tr><th>路线</th><th>方式</th><th>耗时</th><th>详情</th></tr></thead><tbody>${transport + manual || "<tr><td colspan=4>交通信息待确认</td></tr>"}</tbody></table>${days}<h2>${itinerary.budgetBreakdown.some(row => row.value === null) ? "已知部分预算" : "预算参考"} · ${itinerary.estimatedCost === null ? "待确认" : `约 ¥${escapeHtml(itinerary.estimatedCost)}`}</h2><ul>${budget || "<li>预算待确认</li>"}</ul><h2>来源</h2><ul>${sources || "<li>暂无来源</li>"}</ul>${inspirationSection}<h2>待确认</h2><ul>${itinerary.unconfirmed.map((item) => `<li>${escapeHtml(item)}</li>`).join("") || "<li>暂无</li>"}</ul></html>`;
  printWindow.document.open();
  printWindow.document.write(html);
  printWindow.document.close();
  return true;
}
