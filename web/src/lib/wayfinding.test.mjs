import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildWayfindingCard } from "./wayfinding.ts";

describe("buildWayfindingCard", () => {
  it("provides polite localized phrases for overseas and domestic destinations", () => {
    const jp = buildWayfindingCard(
      { title: "清水寺", location: "京都市东山区清水1-294", geo: { latitude: 34.9949, longitude: 135.785 } },
      "京都",
      "第 2 天",
    );
    assert.equal(jp.languageLabel, "日语 / Japanese");
    assert.match(jp.politePhrase, /お願いします/);
    assert.match(jp.googleMapsUrl, /google\.com\/maps/);

    const kr = buildWayfindingCard({ title: "景福宫" }, "首尔");
    assert.equal(kr.languageLabel, "韩语 / Korean");

    const th = buildWayfindingCard({ title: "大皇宫" }, "曼谷");
    assert.equal(th.languageLabel, "泰语 / Thai");

    const fr = buildWayfindingCard({ title: "卢浮宫" }, "巴黎");
    assert.equal(fr.languageLabel, "法语 / French");

    const cn = buildWayfindingCard({ title: "断桥残雪" }, "杭州");
    assert.equal(cn.languageLabel, "中文问路");
    assert.match(cn.navigationUrl, /uri\.amap\.com/);
  });
});
