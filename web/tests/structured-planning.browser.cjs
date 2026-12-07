async (page) => {
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  for (const [name, width, height] of [["desktop", 1440, 960], ["laptop", 1280, 800], ["desktop-min", 1024, 800]]) {
    let query = "";
    let connections = 0;
    let status = "running";
    const events = [];
    const places = [
      { id: "p1", name: "模拟地点甲", geo: { lng: 120.1, lat: 30.2 }, coordinate_system: "GCJ-02", day_indexes: [0] },
      { id: "p2", name: "模拟地点乙", geo: { lng: 120.2, lat: 30.3 }, coordinate_system: "GCJ-02", day_indexes: [1] },
    ];
    const apiHandler = async (route) => {
      const request = route.request();
      const path = new URL(request.url()).pathname;
      const json = (data, status = 200) => route.fulfill({ status, json: data });
      if (path === "/api/models") return json({ default_profile: "local", models: [{ id: "local", label: "模拟本地模型", model: "fixture", configured: true }] });
      if (path === "/api/capabilities") return json({ modules: [] });
      if (path === "/api/sessions") return json({ sessions: [] });
      if (path === "/api/runs" && request.method() === "POST") {
        query = request.postDataJSON().query;
        return json({ run_id: "structured", session_id: "fixture" }, 202);
      }
      if (path === "/api/runs/structured/events") {
        connections += 1;
        const batch = connections === 1 ? [
          { event: "plan_created", label: "已生成任务计划", usage: { prompt_tokens: 100, completion_tokens: 25, cached_tokens: 40 } },
          { event: "tool_result", name: "rail__get-tickets", ok: true },
          { event: "context_assembled", total_tokens: 1000, budget: 4000 },
          { event: "llm_response", usage: { prompt_tokens: 400, completion_tokens: 100, cached_tokens: 80 } },
        ] : [];
        if (connections <= 2) batch.push({ event: "run_progress", phase: "validating", label: "正在核验地图地点", status: "running" });
        if (connections <= 2) batch.push({
          event: "map_preview", map_preview: { request_summary: { destination: "杭州" }, map_places: places.slice(0, connections) },
        });
        events.push(...batch);
        const body = batch.map((event) => `event: ${event.event}\ndata: ${JSON.stringify(event)}\n\n`).join("");
        return route.fulfill({ contentType: "text/event-stream", body: `retry: 1500\n\n${body}` });
      }
      if (path.endsWith("/cancel")) {
        status = "cancelled";
        return json({ status });
      }
      if (path === "/api/runs/structured") return json({ status, run_id: "structured", query, events });
      if (path === "/api/maps/config") return json({ js_available: false, preview_available: false, center: null });
      return json({ runs: [] });
    };
    await page.route("**/api/**", apiHandler);
    await page.setViewportSize({ width, height });
    await page.goto("http://127.0.0.1:5173");
    await page.getByRole("button", { name: "规划行程", exact: true }).click();
    await page.screenshot({ path: `${outDir}/plan-home-${name}.png` });
    await page.getByRole("navigation", { name: "旅行导航" }).getByRole("button", { name: "设置", exact: true }).click();
    await page.getByRole("combobox", { name: "出发省份或地区" }).selectOption({ label: "上海市" });
    await page.getByRole("combobox", { name: "出发城市或地区" }).selectOption({ label: "上海市" });
    await page.getByRole("button", { name: "关闭规划设置" }).click();
    check((await page.getByLabel("出发地", { exact: true }).inputValue()).startsWith("上海"), "Default origin fills an untouched form");
    await page.getByLabel("出发地", { exact: true }).fill("上海市");
    await page.getByRole("button", { name: "添加途经点" }).click();
    check(await page.getByLabel("途经点 1", { exact: true }).evaluate(input => document.activeElement === input), "A new stop receives keyboard focus");
    await page.getByRole("button", { name: "添加途经点" }).click();
    await page.getByLabel("途经点 1", { exact: true }).fill("苏州");
    await page.getByRole("combobox", { name: "途经点 1 的安排" }).selectOption("中转");
    await page.getByRole("button", { name: "移除途经点 2" }).click();
    await page.getByLabel("最终目的地").fill("杭州");
    await page.getByLabel("出发日期").fill("2026-11-08");
    await page.getByLabel("结束日期").fill("2026-11-09");
    await page.getByLabel("旅行偏好").fill("优先高铁二等座");
    await page.getByRole("button", { name: "问一问", exact: true }).click();
    await page.getByRole("button", { name: "规划行程", exact: true }).click();
    check(await page.getByLabel("旅行偏好").inputValue() === "优先高铁二等座", "Switching mode must retain the draft");
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Planning form overflowed");
    await page.getByRole("button", { name: "生成行程" }).scrollIntoViewIfNeeded();
    await page.locator(".composer-wrap").screenshot({ path: `${outDir}/plan-${name}.png` });
    await page.getByRole("button", { name: "生成行程" }).click();
    const map = page.getByRole("region", { name: "实时规划地图" });
    await map.getByText("已定位 1 个地点", { exact: false }).waitFor();
    await map.getByText("已定位 2 个地点", { exact: false }).waitFor();
    await page.getByText("正在核验地图地点", { exact: true }).waitFor();
    await map.getByRole("button", { name: /第 2 天.*模拟地点乙/ }).first().waitFor();
    check(query.includes("出发地：上海市\n1. 中转：苏州\n最终目的地：杭州"), "The submitted route is incorrect");
    check(query.includes("旅行偏好：优先高铁二等座"), "Preferences were lost");
    await page.getByText(/上下文 约 25% · 缓存 24%/).waitFor();
    await map.scrollIntoViewIfNeeded();
    await page.screenshot({ path: `${outDir}/plan-live-${name}.png` });
    await page.getByRole("button", { name: "问一问", exact: true }).click();
    await page.getByText(/上下文 约 25% · 缓存 24%/).waitFor();
    await page.getByRole("button", { name: "停止规划" }).click();
    await map.waitFor({ state: "detached" });
    await page.getByRole("button", { name: "规划行程", exact: true }).click();
    check(await page.getByLabel("途经点 1", { exact: true }).inputValue() === "苏州", "Stopping must retain route stops");
    await page.unroute("**/api/**", apiHandler);
  }
  return { passed: true };
}
