import assert from "node:assert/strict";
import test from "node:test";
import {
  convertCnyToForeign,
  convertForeignToCny,
  detectCurrencyForDestination,
  formatForeignAmount,
} from "./currency.ts";

test("detectCurrencyForDestination resolves overseas and SAR destinations and skips domestic cities", () => {
  assert.equal(detectCurrencyForDestination("东京")?.code, "JPY");
  assert.equal(detectCurrencyForDestination("曼谷")?.code, "THB");
  assert.equal(detectCurrencyForDestination("巴黎自由行")?.code, "EUR");
  assert.equal(detectCurrencyForDestination("中国香港")?.code, "HKD");
  assert.equal(detectCurrencyForDestination("杭州"), null);
  assert.equal(detectCurrencyForDestination("苏州"), null);
});

test("bidirectional currency conversion handles unitBase 1 and 100 accurately", () => {
  const jpy = detectCurrencyForDestination("东京");
  assert.ok(jpy);
  const foreignFromCny = convertCnyToForeign(470, jpy, 4.7);
  assert.ok(Math.abs(foreignFromCny - 10000) < 1e-6);
  const cnyBack = convertForeignToCny(10000, jpy, 4.7);
  assert.ok(Math.abs(cnyBack - 470) < 1e-6);
  assert.equal(formatForeignAmount(foreignFromCny, jpy), "¥ 10,000");

  const usd = detectCurrencyForDestination("纽约");
  assert.ok(usd);
  const usdAmount = convertCnyToForeign(725, usd, 7.25);
  assert.ok(Math.abs(usdAmount - 100) < 1e-6);
  assert.equal(formatForeignAmount(usdAmount, usd), "$ 100");
});
