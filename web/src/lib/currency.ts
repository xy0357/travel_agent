export interface CurrencyInfo {
  code: string;
  symbol: string;
  name: string;
  /** Display unit base for reference rate (e.g. 1 USD = X CNY; 100 JPY = Y CNY). */
  unitBase: 1 | 100;
  /** Approximate static CNY value per `unitBase` foreign currency units (reference only). */
  refCnyPerBase: number;
  regionType: "foreign" | "hk_mo" | "tw";
  keywords: string[];
  docTip: string;
  adapterTip: string;
}

export const REFERENCE_CURRENCIES: CurrencyInfo[] = [
  {
    code: "JPY",
    symbol: "¥",
    name: "日元",
    unitBase: 100,
    refCnyPerBase: 4.7,
    regionType: "foreign",
    keywords: ["日本", "东京", "大阪", "京都", "北海道", "冲绳", "福冈", "名古屋", "奈良", "神户", "札幌"],
    docTip: "核对护照有效期（建议剩余6个月以上）及日本签证 / 入境 Visit Japan Web",
    adapterTip: "日本电压为 100V 双扁脚插座，确认充电器支持 100–240V 宽电压",
  },
  {
    code: "KRW",
    symbol: "₩",
    name: "韩元",
    unitBase: 100,
    refCnyPerBase: 0.52,
    regionType: "foreign",
    keywords: ["韩国", "首尔", "济州岛", "釜山"],
    docTip: "核对护照有效期（建议剩余6个月以上）及韩国签证 / K-ETA 或入境卡",
    adapterTip: "准备德标双圆脚电源转换插头（韩国 220V）",
  },
  {
    code: "THB",
    symbol: "฿",
    name: "泰铢",
    unitBase: 100,
    refCnyPerBase: 21.0,
    regionType: "foreign",
    keywords: ["泰国", "曼谷", "普吉岛", "清迈", "芭提雅"],
    docTip: "核对护照有效期（建议剩余6个月以上）及泰国免签/入境要求与返程机票单",
    adapterTip: "准备两脚扁/圆通用或欧标电源插头（泰国 220V）",
  },
  {
    code: "SGD",
    symbol: "S$",
    name: "新加坡元",
    unitBase: 1,
    refCnyPerBase: 5.4,
    regionType: "foreign",
    keywords: ["新加坡"],
    docTip: "核对护照有效期（建议剩余6个月以上）并在行前 3 天内填写 SG Arrival Card",
    adapterTip: "准备英标三脚电源转换插头（新加坡 230V）",
  },
  {
    code: "MYR",
    symbol: "RM",
    name: "马来西亚林吉特",
    unitBase: 1,
    refCnyPerBase: 1.65,
    regionType: "foreign",
    keywords: ["马来西亚", "吉隆坡", "槟城"],
    docTip: "核对护照有效期（建议剩余6个月以上）并行前填写马来西亚 MDAC 电子入境卡",
    adapterTip: "准备英标三脚电源转换插头（马来西亚 240V）",
  },
  {
    code: "IDR",
    symbol: "Rp",
    name: "印尼盾",
    unitBase: 100,
    refCnyPerBase: 0.045,
    regionType: "foreign",
    keywords: ["印尼", "印度尼西亚", "巴厘岛"],
    docTip: "核对护照有效期（6个月以上）及印尼落地签/电子签与旅游税（如巴厘岛）",
    adapterTip: "准备欧标两圆脚电源转换插头（印尼 230V）",
  },
  {
    code: "VND",
    symbol: "₫",
    name: "越南盾",
    unitBase: 100,
    refCnyPerBase: 0.028,
    regionType: "foreign",
    keywords: ["越南", "胡志明市", "河内", "岘港"],
    docTip: "核对护照有效期（建议剩余6个月以上）及越南电子签 / 另纸签",
    adapterTip: "准备欧标/美标两脚电源插头（越南 220V）",
  },
  {
    code: "HKD",
    symbol: "HK$",
    name: "港元",
    unitBase: 1,
    refCnyPerBase: 0.93,
    regionType: "hk_mo",
    keywords: ["香港"],
    docTip: "核对往来港澳通行证及有效香港签注",
    adapterTip: "准备英标三脚电源转换插头（香港）",
  },
  {
    code: "MOP",
    symbol: "MOP$",
    name: "澳门元",
    unitBase: 1,
    refCnyPerBase: 0.9,
    regionType: "hk_mo",
    keywords: ["澳门"],
    docTip: "核对往来港澳通行证及有效澳门签注",
    adapterTip: "准备英标三脚电源转换插头（澳门）",
  },
  {
    code: "TWD",
    symbol: "NT$",
    name: "新台币",
    unitBase: 100,
    refCnyPerBase: 22.5,
    regionType: "tw",
    keywords: ["台湾", "台北", "高雄", "台中", "台南", "花莲", "垦丁"],
    docTip: "核对相关出入台湾证件及有效签注/入台许可",
    adapterTip: "台湾电压 110V 双扁脚插座，确认随身电器支持 100–240V 宽电压",
  },
  {
    code: "EUR",
    symbol: "€",
    name: "欧元",
    unitBase: 1,
    refCnyPerBase: 7.85,
    regionType: "foreign",
    keywords: ["法国", "巴黎", "意大利", "罗马", "米兰", "威尼斯", "佛罗伦萨", "西班牙", "巴塞罗那", "马德里", "德国", "柏林", "慕尼黑", "奥地利", "维也纳", "荷兰", "阿姆斯特丹", "布拉格", "欧洲"],
    docTip: "核对护照有效期（归国后仍有3个月以上）及申根签证与境外医疗保险",
    adapterTip: "准备欧标两圆脚电源转换插头（欧洲大陆 230V）",
  },
  {
    code: "GBP",
    symbol: "£",
    name: "英镑",
    unitBase: 1,
    refCnyPerBase: 9.2,
    regionType: "foreign",
    keywords: ["英国", "伦敦", "爱丁堡"],
    docTip: "核对护照有效期及英国签证（含 ETA 要求）",
    adapterTip: "准备英标三脚电源转换插头（英国 230V）",
  },
  {
    code: "CHF",
    symbol: "CHF",
    name: "瑞士法郎",
    unitBase: 1,
    refCnyPerBase: 8.2,
    regionType: "foreign",
    keywords: ["瑞士", "苏黎世", "日内瓦"],
    docTip: "核对护照有效期及申根签证（瑞士属于申根区）",
    adapterTip: "准备瑞士 J 型三圆脚或欧标 C 型两圆脚转换插头",
  },
  {
    code: "USD",
    symbol: "$",
    name: "美元",
    unitBase: 1,
    refCnyPerBase: 7.25,
    regionType: "foreign",
    keywords: ["美国", "纽约", "洛杉矶", "旧金山", "西雅图", "马尔代夫", "北美"],
    docTip: "核对护照有效期（6个月以上）及目的地签证 / EVUS 登记",
    adapterTip: "准备美标电源插头或英标转换插头并确认电器支持 110–240V",
  },
  {
    code: "CAD",
    symbol: "CA$",
    name: "加拿大元",
    unitBase: 1,
    refCnyPerBase: 5.2,
    regionType: "foreign",
    keywords: ["加拿大", "温哥华", "多伦多"],
    docTip: "核对护照有效期及加拿大签证 / eTA",
    adapterTip: "加拿大电压 120V 双扁脚，确认随身电器支持 100–240V 宽电压",
  },
  {
    code: "AUD",
    symbol: "A$",
    name: "澳元",
    unitBase: 1,
    refCnyPerBase: 4.75,
    regionType: "foreign",
    keywords: ["澳大利亚", "澳洲", "悉尼", "墨尔本"],
    docTip: "核对护照有效期（建议6个月以上）及澳大利亚电子签证",
    adapterTip: "准备澳标三脚扁斜插电源转换器（澳大利亚 230V）",
  },
  {
    code: "NZD",
    symbol: "NZ$",
    name: "新西兰元",
    unitBase: 1,
    refCnyPerBase: 4.3,
    regionType: "foreign",
    keywords: ["新西兰", "奥克兰", "皇后镇"],
    docTip: "核对护照有效期及新西兰签证 / NZeTA 与 IVL 旅客税",
    adapterTip: "准备澳标三脚扁斜插电源转换器（新西兰 230V）",
  },
  {
    code: "AED",
    symbol: "AED",
    name: "阿联酋迪拉姆",
    unitBase: 1,
    refCnyPerBase: 1.97,
    regionType: "foreign",
    keywords: ["阿联酋", "迪拜", "阿布扎比"],
    docTip: "核对护照有效期（建议6个月以上，阿联酋对部分护照免签）",
    adapterTip: "准备英标三脚电源转换插头（阿联酋 230V）",
  },
];

export function detectCurrencyForDestination(destination: string): CurrencyInfo | null {
  const normalized = String(destination || "").trim();
  if (!normalized) return null;
  for (const currency of REFERENCE_CURRENCIES) {
    if (currency.keywords.some((kw) => normalized.includes(kw))) {
      return currency;
    }
  }
  return null;
}

export function convertCnyToForeign(
  cnyAmount: number,
  currency: CurrencyInfo,
  customRatePerBase?: number,
): number {
  const rate = customRatePerBase && customRatePerBase > 0 ? customRatePerBase : currency.refCnyPerBase;
  if (!Number.isFinite(cnyAmount) || rate <= 0) return 0;
  return (cnyAmount / rate) * currency.unitBase;
}

export function convertForeignToCny(
  foreignAmount: number,
  currency: CurrencyInfo,
  customRatePerBase?: number,
): number {
  const rate = customRatePerBase && customRatePerBase > 0 ? customRatePerBase : currency.refCnyPerBase;
  if (!Number.isFinite(foreignAmount) || rate <= 0) return 0;
  return (foreignAmount / currency.unitBase) * rate;
}

export function formatForeignAmount(amount: number, currency: CurrencyInfo): string {
  if (!Number.isFinite(amount)) return "—";
  const maxDecimals = currency.unitBase === 100 && Math.abs(amount) >= 100 ? 0 : 2;
  return `${currency.symbol} ${amount.toLocaleString("zh-CN", {
    minimumFractionDigits: 0,
    maximumFractionDigits: maxDecimals,
  })}`;
}
