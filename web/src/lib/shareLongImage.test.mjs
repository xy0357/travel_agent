import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildShareImageModel, wrapShareText } from "./shareLongImage.ts";

const sampleItinerary = {
  title: "杭州西湖亲子轻松两日游",
  destination: "杭州",
  dateRange: "2026-10-01 至 2026-10-02",
  travelers: 3,
  budget: 3600,
  estimatedCost: 3420,
  budgetBreakdown: [],
  summary: "高铁往返杭州，慢节奏游览西湖与灵隐。",
  transport: [
    {
      mode: "rail",
      dayIndex: 0,
      from: "上海虹桥",
      to: "杭州东",
      duration: "65分钟",
      availableWindow: "08:00-09:05",
      detail: "G7301 二等座 ¥73/人",
    },
    {
      mode: "rail",
      dayIndex: 1,
      from: "杭州东",
      to: "上海虹桥",
      duration: "65分钟",
      availableWindow: "17:00-18:05",
      detail: "G7322 二等座 ¥73/人",
    },
  ],
  days: [
    {
      date: "2026-10-01",
      label: "第1天 · 西湖环湖",
      weather: "多云",
      temperature: "18-24°C",
      items: [
        {
          title: "断桥残雪慢走",
          kind: "attraction",
          fixedTime: false,
          start: "09:40",
          end: "11:20",
          location: "白堤北口",
          description: "沿白堤散步拍照，适合推车",
        },
        {
          title: "杭州西湖君悦酒店",
          kind: "stay",
          fixedTime: true,
          start: "19:30",
          end: "20:00",
          location: "湖滨路28号",
          description: "已确认入住",
        },
      ],
    },
    {
      date: "2026-10-02",
      label: "第2天 · 灵隐禅意",
      weather: "小雨",
      temperature: "17-21°C",
      items: [
        {
          title: "灵隐寺祈福",
          kind: "attraction",
          fixedTime: false,
          start: "09:00",
          end: "11:30",
          location: "灵隐路法云弄1号",
          description: "避开人流早入园",
        },
      ],
    },
  ],
  unconfirmed: [
    "提前3天预约灵隐飞来峰门票",
    "第2天预报小雨，记得带折叠伞",
    "核对酒店儿童加床政策",
    "返程提前45分钟抵达杭州东站",
    "第5条超出上限不应渲染到长图底部",
  ],
  sources: [],
};

describe("wrapShareText", () => {
  it("wraps CJK and mixed Latin text respecting width units", () => {
    const lines = wrapShareText("杭州西湖断桥残雪与灵隐寺亲子半日游推荐路线", 16);
    assert.ok(lines.length >= 2);
    assert.ok(lines.every((line) => line.length > 0));
  });

  it("preserves explicit newlines and ignores blank lines", () => {
    const lines = wrapShareText("第一行说明\n\n第二行提醒", 40);
    assert.deepEqual(lines, ["第一行说明", "第二行提醒"]);
  });
});

describe("buildShareImageModel", () => {
  it("builds full-trip share card model with all days and capped reminders", () => {
    const model = buildShareImageModel(sampleItinerary, "all");
    assert.equal(model.scopeLabel, "全程 2 天总览");
    assert.equal(model.days.length, 2);
    assert.equal(model.transports.length, 2);
    assert.equal(model.transports[0].badge, "高铁");
    assert.equal(model.tips.length, 4);
    assert.equal(model.days[0].items[1].fixed, true);
  });

  it("filters single-day scope transport and day list accurately", () => {
    const model = buildShareImageModel(sampleItinerary, 1);
    assert.equal(model.scopeLabel, "第 2 天行程卡片");
    assert.equal(model.days.length, 1);
    assert.equal(model.days[0].index, 1);
    assert.equal(model.days[0].weatherSummary, "小雨 · 17-21°C");
    assert.equal(model.transports.length, 1);
    assert.equal(model.transports[0].title, "杭州东 → 上海虹桥");
  });
});
