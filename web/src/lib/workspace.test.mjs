import assert from "node:assert/strict";
import test from "node:test";
import {
  amountInCents,
  buildCrossDayMovePrompt,
  buildReorderPrompt,
  buildSmartChecklist,
  buildWishlistAddPrompt,
  computeSettlements,
  inferWishlistCategory,
  parseDragPayload,
  preparationTemplate,
  serializeDragPayload,
  totalExpenses,
} from "./workspace.ts";

test("manual expenses use bounded exact integer cents", () => {
  assert.equal(amountInCents("0.01"), 1);
  assert.equal(amountInCents("10.1"), 1010);
  assert.equal(amountInCents("1000000"), 100000000);
  for (const invalid of ["0", "-1", "1.001", "1e3", "Infinity", "1000001", "1,000", ""]) assert.equal(amountInCents(invalid), null);
  assert.equal(totalExpenses([{ amount_cents: 10 }, { amount_cents: 20 }]), 30);
});

test("preparation template is a finite set of user-confirmed tasks", () => {
  assert.equal(new Set(preparationTemplate).size, preparationTemplate.length);
  assert.ok(preparationTemplate.length > 0 && preparationTemplate.length < 20);
});

test("buildSmartChecklist adapts to rainy weather, temperature, rail, rules, and lodging", () => {
  const tasks = buildSmartChecklist({
    title: "苏州 2天",
    destination: "苏州",
    dateRange: "2026-10-01 至 2026-10-02",
    travelers: 2,
    budget: 2000,
    estimatedCost: 1400,
    budgetBreakdown: [{ label: "住宿酒店", value: 400 }],
    summary: "测试",
    transport: [{ from: "上海", to: "苏州", mode: "高铁", duration: "25分钟", detail: "G7012", source: { kind: "tool", label: "12306" } }],
    days: [
      {
        date: "2026-10-01",
        label: "第 1 天",
        weather: "中雨",
        temperature: "3–8°C",
        items: [],
        source: { kind: "tool", label: "气象" },
      },
      {
        date: "2026-10-02",
        label: "第 2 天",
        weather: "晴",
        temperature: "18–31°C",
        items: [],
        source: { kind: "tool", label: "气象" },
      },
    ],
    unconfirmed: [],
    sources: [],
    attractionRules: [{ name: "拙政园", status: "current", note: "需预约", sourceUrl: "https://example.com", checkedAt: "2026-10-01" }],
  });
  assert.equal(new Set(tasks).size, tasks.length);
  assert.ok(tasks.some((item) => item.includes("雨具")));
  assert.ok(tasks.some((item) => item.includes("保暖")));
  assert.ok(tasks.some((item) => item.includes("防晒")));
  assert.ok(tasks.some((item) => item.includes("高铁")));
  assert.ok(tasks.some((item) => item.includes("拙政园")));
  assert.ok(tasks.some((item) => item.includes("住宿")));
});

test("computeSettlements preserves exact integer cents", () => {
  const { perMember, transfers } = computeSettlements(
    [
      { id: "e1", label: "打车", amount_cents: 100, category: "交通", paid_by: "Alice", split_among: ["Alice", "Bob", "Carol"] },
      { id: "e2", label: "午饭", amount_cents: 90, category: "餐饮", paid_by: "Bob", split_among: ["Bob", "Carol"] },
    ],
    ["Alice", "Bob", "Carol"],
  );
  const byName = Object.fromEntries(perMember.map((m) => [m.name, m]));
  assert.equal(byName.Alice.shareCents, 34);
  assert.equal(byName.Bob.shareCents, 33 + 45);
  assert.equal(byName.Carol.shareCents, 33 + 45);
  assert.equal(byName.Alice.netCents + byName.Bob.netCents + byName.Carol.netCents, 0);
  const totalTransferred = transfers.reduce((sum, t) => sum + t.amountCents, 0);
  assert.equal(totalTransferred, 78);
  assert.deepEqual(transfers, [
    { from: "Carol", to: "Alice", amountCents: 66 },
    { from: "Carol", to: "Bob", amountCents: 12 },
  ]);
});

test("settlement suggestions balance every member in a case with a shorter alternative", () => {
  const expenses = [
    { id: "1", label: "门票", amount_cents: 700, paid_by: "甲", split_among: ["丙"] },
    { id: "2", label: "车票", amount_cents: 600, paid_by: "甲", split_among: ["丁"] },
    { id: "3", label: "午餐", amount_cents: 800, paid_by: "乙", split_among: ["戊"] },
  ];
  const members = ["甲", "乙", "丙", "丁", "戊"];
  const { perMember, transfers } = computeSettlements(expenses, members);
  const alternative = [
    { from: "丙", to: "甲", amountCents: 700 },
    { from: "丁", to: "甲", amountCents: 600 },
    { from: "戊", to: "乙", amountCents: 800 },
  ];
  assert.equal(transfers.length, 4);
  for (const settlement of [transfers, alternative]) {
    for (const { name, netCents } of perMember) {
      const transferNet = settlement.reduce((net, transfer) =>
        net + (transfer.to === name ? transfer.amountCents : 0) - (transfer.from === name ? transfer.amountCents : 0),
      0);
      assert.equal(transferNet, netCents, name);
    }
  }
});

test("buildSmartChecklist includes overseas passport, adapter, roaming, and currency tips for international trips", () => {
  const baseItinerary = {
    title: "测试行程",
    destination: "东京",
    dateRange: "2026-11-01 至 2026-11-04",
    travelers: 2,
    budget: 15000,
    estimatedCost: 11000,
    budgetBreakdown: [],
    summary: "",
    transport: [],
    days: [{ date: "2026-11-01", label: "第 1 天", weather: "晴", temperature: "15–20°C", items: [], source: { kind: "tool", label: "气象" } }],
    unconfirmed: [],
    sources: [],
  };

  const tokyoTasks = buildSmartChecklist(baseItinerary);
  assert.ok(tokyoTasks.some((item) => item.includes("护照") && item.includes("签证")));
  assert.ok(tokyoTasks.some((item) => item.includes("100V")));
  assert.ok(tokyoTasks.some((item) => item.includes("eSIM")));
  assert.ok(tokyoTasks.some((item) => item.includes("JPY")));

  const hkTasks = buildSmartChecklist({ ...baseItinerary, destination: "香港" });
  assert.ok(hkTasks.some((item) => item.includes("港澳通行证")));
  assert.ok(hkTasks.some((item) => item.includes("HKD")));

  const suzhouTasks = buildSmartChecklist({ ...baseItinerary, destination: "苏州" });
  assert.ok(suzhouTasks.includes("核对身份证件与出行日期"));
  assert.ok(!suzhouTasks.some((item) => item.includes("eSIM")));
});

test("wishlist categorization, drag payload round-trip, and schedule prompts work deterministically", () => {
  assert.equal(inferWishlistCategory("一兰拉面"), "food");
  assert.equal(inferWishlistCategory("平江路"), "sight");

  assert.equal(
    buildWishlistAddPrompt({ name: "一兰拉面", category: "food" }, 0),
    "@本地模型 第1天把「一兰拉面」加入行程，作为餐饮美食安排",
  );
  assert.equal(
    buildWishlistAddPrompt({ name: "浅草寺", category: "sight" }, 1),
    "@本地模型 第2天把「浅草寺」加入行程",
  );
  assert.equal(
    buildReorderPrompt(0, "晴空塔展望台", "浅草寺", "before"),
    "@本地模型 第1天调整顺序：把「晴空塔展望台」移到「浅草寺」前面",
  );
  assert.equal(
    buildCrossDayMovePrompt(0, "平江路", 1),
    "@本地模型 把第1天的「平江路」移到第2天",
  );

  const rawItem = serializeDragPayload({
    kind: "itinerary-item",
    dayIndex: 1,
    itemIndex: 2,
    title: "浅草寺",
  });
  assert.deepEqual(parseDragPayload(rawItem), {
    kind: "itinerary-item",
    dayIndex: 1,
    itemIndex: 2,
    title: "浅草寺",
  });
  assert.equal(parseDragPayload("not-json"), null);
});
