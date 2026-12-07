import type { GeoPoint } from "../types";

export interface WayfindingCardData {
  title: string;
  address: string;
  destination: string;
  dayLabel: string;
  timeRange: string;
  politePhrase: string;
  localHint: string;
  languageLabel: string;
  navigationUrl: string;
  googleMapsUrl: string;
  geo?: GeoPoint;
}

interface PhraseSpec {
  keywords: string[];
  languageLabel: string;
  politePhrase: string;
  localHint: string;
}

const PHRASE_SPECS: PhraseSpec[] = [
  {
    keywords: ["日本", "东京", "大阪", "京都", "北海道", "札幌", "冲绳", "福冈", "名古屋", "奈良", "神户", "横滨"],
    languageLabel: "日语 / Japanese",
    politePhrase: "すみません、こちらまでお願いします。",
    localHint: "请出租车司机或路人看下方地名与地址即可。",
  },
  {
    keywords: ["韩国", "首尔", "釜山", "济州", "仁川"],
    languageLabel: "韩语 / Korean",
    politePhrase: "안녕하세요, 여기로 가주세요.",
    localHint: "请向司机展示下方地名与地址。",
  },
  {
    keywords: ["泰国", "曼谷", "清迈", "普吉", "芭提雅", "苏梅"],
    languageLabel: "泰语 / Thai",
    politePhrase: "กรุณาไปส่งที่นี่ด้วยครับ/ค่ะ",
    localHint: "上车前可出示下方名称并确认打表（By meter）。",
  },
  {
    keywords: ["法国", "巴黎", "尼斯", "里昂"],
    languageLabel: "法语 / French",
    politePhrase: "Bonjour, veuillez m'emmener à cette adresse, s'il vous plaît.",
    localHint: "Show the address below to your driver or concierge.",
  },
  {
    keywords: ["德国", "柏林", "慕尼黑", "法兰克福", "奥地利", "维也纳", "瑞士", "苏黎世", "日内瓦"],
    languageLabel: "德语 / German",
    politePhrase: "Entschuldigung, bringen Sie mich bitte zu dieser Adresse.",
    localHint: "Show the address below to your driver.",
  },
  {
    keywords: ["意大利", "罗马", "米兰", "威尼斯", "佛罗伦萨"],
    languageLabel: "意大利语 / Italian",
    politePhrase: "Per favore, mi porti a questo indirizzo.",
    localHint: "Show the address below to your driver.",
  },
  {
    keywords: ["西班牙", "巴塞罗那", "马德里", "塞维利亚"],
    languageLabel: "西班牙语 / Spanish",
    politePhrase: "Por favor, lléveme a esta dirección.",
    localHint: "Show the address below to your driver.",
  },
  {
    keywords: [
      "新加坡", "伦敦", "英国", "纽约", "洛杉矶", "旧金山", "西雅图", "温哥华", "多伦多",
      "悉尼", "墨尔本", "奥克兰", "巴厘岛", "吉隆坡", "槟城", "迪拜", "马尔代夫", "美国", "澳大利亚",
    ],
    languageLabel: "英语 / English",
    politePhrase: "Excuse me, please take me to this address.",
    localHint: "You can show this full-screen card directly to your driver.",
  },
];

function detectPhraseSpec(destination: string): Omit<PhraseSpec, "keywords"> {
  const dest = String(destination || "").trim();
  for (const spec of PHRASE_SPECS) {
    if (spec.keywords.some((kw) => dest.includes(kw))) {
      return spec;
    }
  }
  if (/[a-zA-Z]{3,}/.test(dest)) {
    return PHRASE_SPECS[PHRASE_SPECS.length - 1];
  }
  return {
    languageLabel: "中文问路",
    politePhrase: "师傅您好，麻烦带我去这个地方：",
    localHint: "可直接全屏横举给司机或路人查看。",
  };
}

export function buildWayfindingCard(
  item: {
    title: string;
    location?: string;
    start?: string;
    end?: string;
    geo?: GeoPoint;
    coordinateSystem?: "GCJ-02" | "WGS84";
  },
  destination: string,
  dayLabel = "",
): WayfindingCardData {
  const title = item.title?.trim() || "目的地";
  const address = item.location?.trim() || (destination ? `${destination} · ${title}` : title);
  const spec = detectPhraseSpec(destination);
  const timeRange =
    item.start && item.end ? `${item.start} – ${item.end}` : item.start ? item.start : "";

  const coordParam = item.geo
    ? `${item.geo.longitude.toFixed(6)},${item.geo.latitude.toFixed(6)}`
    : "";
  const amapCoord = item.coordinateSystem === "WGS84" ? "wgs84" : "gaode";
  const navigationUrl = item.geo
    ? `https://uri.amap.com/marker?position=${coordParam}&name=${encodeURIComponent(title)}&coordinate=${amapCoord}&callnative=0`
    : `https://uri.amap.com/search?keyword=${encodeURIComponent(`${destination} ${title}`.trim())}`;

  const googleMapsUrl = item.geo
    ? `https://www.google.com/maps/search/?api=1&query=${item.geo.latitude.toFixed(6)},${item.geo.longitude.toFixed(6)}`
    : `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(`${title} ${destination}`.trim())}`;

  return {
    title,
    address,
    destination: destination || "",
    dayLabel,
    timeRange,
    politePhrase: spec.politePhrase,
    localHint: spec.localHint,
    languageLabel: spec.languageLabel,
    navigationUrl,
    googleMapsUrl,
    geo: item.geo,
  };
}
