async (page) => {
  await page.route("**/src/main.tsx", route => route.abort("failed"));
  await page.goto("http://127.0.0.1:5173", { waitUntil: "domcontentloaded" });
  const status = page.locator("#startup-message");
  await status.filter({ hasText: "暂时未能打开" }).waitFor();
  if (!(await status.innerText()).includes("错误")) throw new Error("Failed startup must explain the loading failure");
  if (await page.locator("#root > *").count() !== 1) throw new Error("Startup failure should keep a visible fallback");
  await page.unroute("**/src/main.tsx");
  await page.addInitScript(() => {
    delete Object.fromEntries;
    delete Object.hasOwn;
    delete Array.prototype.flatMap;
  });
  const record = { run_id: "legacy-trip", session_id: "legacy-session", status: "submitted", query: "旧浏览器历史", answer: "**旧浏览器兼容**", itinerary: { request_summary: { destination: "杭州" }, days: [], unconfirmed: [] }, messages: [], events: [] };
  await page.route("**/api/**", route => {
    const path = new URL(route.request().url()).pathname;
    const json = value => route.fulfill({ contentType: "application/json", body: JSON.stringify(value) });
    if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", label: "测试模型", configured: true }] });
    if (path === "/api/sessions") return json({ sessions: [{ session_id: record.session_id, title: record.query, latest_run_id: record.run_id }] });
    if (path === "/api/runs") return json({ runs: [record] });
    if (path === "/api/runs/legacy-trip") return json(record);
    return json({});
  });
  await page.goto("http://127.0.0.1:5173", { waitUntil: "domcontentloaded" });
  await page.getByRole("textbox", { name: "输入旅行需求", exact: true }).waitFor();
  const compatibility = await page.evaluate(() => {
    const value = [1, , 3].flatMap((item, index) => [item, index]);
    const own = Object.create({ inherited: true });
    own.value = undefined;
    let rejectsNull = false;
    try { Object.hasOwn(null, "value"); } catch (error) { rejectsNull = error instanceof TypeError; }
    return { value, objectFromEntriesStillAbsent: typeof Object.fromEntries === "undefined", ownsValue: Object.hasOwn(own, "value"), ownsInherited: Object.hasOwn(own, "inherited"), rejectsNull };
  });
  if (JSON.stringify(compatibility.value) !== JSON.stringify([1, 0, 3, 2])) throw new Error("flatMap fallback must preserve array mapping and skip holes");
  if (!compatibility.objectFromEntriesStillAbsent) throw new Error("Application should not depend on Object.fromEntries");
  if (!compatibility.ownsValue || compatibility.ownsInherited || !compatibility.rejectsNull) throw new Error("Object.hasOwn fallback must distinguish own and inherited properties and reject null");
  await page.getByRole("button", { name: "打开历史导航", exact: true }).click();
  await page.getByRole("button", { name: /旧浏览器历史/ }).click();
  await page.getByText("旧浏览器兼容", { exact: true }).waitFor();
  if (await page.getByText("此区域暂时无法显示").count()) throw new Error("History Markdown must render when Object.hasOwn is missing");
  return { passed: true, realModelCalls: 0 };
}
