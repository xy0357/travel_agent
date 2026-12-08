async (page) => {
  const check = (ok, message) => { if (!ok) throw new Error(message); };
  const errors = [];
  let createCalls = 0;
  page.on("pageerror", error => errors.push(error.message));
  const itinerary = { answer: "合成界面验收资料，不代表实时行程。", request_summary: { destination: "杭州", travelers: 2, start_date: "2026-11-01", end_date: "2026-11-03" },
    days: [{ date: "2026-11-01", items: [{ title: "沿西湖慢行", source: { kind: "inference" } }] }], transport: [], unconfirmed: ["往返班次与景点预约待核验。"] };
  const record = { run_id: "brand-trip", session_id: "brand-session", status: "submitted", query: "杭州旅行 · 视觉验收", itinerary, answer: itinerary.answer, messages: [], events: [
    { event: "run_start", model: "qwen3.5:4b-64k" },
    { event: "model_fallback", model: "deepseek-chat" },
  ] };
  await page.addInitScript(() => {
    let seed = 42;
    Math.random = () => { seed = (1664525 * seed + 1013904223) >>> 0; return seed / 4294967296; };
    window.initialLayoutShifts = [];
    new PerformanceObserver(list => {
      for (const entry of list.getEntries()) if (!entry.hadRecentInput) window.initialLayoutShifts.push(entry.value);
    }).observe({ type: "layout-shift", buffered: true });
  });
  await page.route("**/api/**", route => {
    const path = new URL(route.request().url()).pathname;
    const json = value => route.fulfill({ contentType: "application/json", body: JSON.stringify(value) });
    if (path === "/api/runs" && route.request().method() === "POST") createCalls += 1;
    if (path === "/api/models") return json({ default_profile: "fixture", models: [{ id: "fixture", label: "界面验收模型", configured: true }] });
    if (path === "/api/sessions") return json({ sessions: [{ session_id: record.session_id, title: record.query, latest_run_id: record.run_id }] });
    if (path === "/api/runs") return json({ runs: [record] });
    if (path === "/api/runs/brand-trip") return json(record);
    if (path.endsWith("/workspace")) return json({ revision: 0, updated_at: null, document: { notes: "", tasks: [], expenses: [] } });
    return json({});
  });
  await page.setViewportSize({ width: 1440, height: 1100 });
  await page.goto("http://127.0.0.1:5173", { waitUntil: "networkidle" });
  await page.evaluate(async () => { await document.fonts.ready; await Promise.all([...document.images].map(image => image.decode().catch(() => {}))); });
  const initialLayoutShift = await page.evaluate(() => window.initialLayoutShifts.reduce((sum, value) => sum + value, 0));
  check(initialLayoutShift < 0.1, `Startup must not cause a large layout shift: ${initialLayoutShift}`);
  check(await page.locator(".planning-note").count() === 0, "Decorative sidebar photograph must be removed");
  const hero = await page.locator(".catalog-cover").evaluate(element => ({ radius: getComputedStyle(element).borderRadius, shadow: getComputedStyle(element).boxShadow }));
  check(hero.radius === "0px" && hero.shadow === "none", "Cover photography has a clean editorial boundary");
  check(!(await page.locator(".sidebar").isVisible()), "Arrival page must not look like the dashboard shell");
  check((await page.locator(".catalog-cover").boundingBox()).width >= 480, "Photography has its own substantial editorial column");
  check(await page.locator(".catalog-introduction h1").evaluate(element => parseFloat(getComputedStyle(element).fontSize) >= 44), "Desktop heading has a clear display hierarchy");
  check(await page.locator(".catalog-introduction h1").evaluate(element => getComputedStyle(element).fontFamily.includes("Segoe UI")), "Home heading uses the workspace font stack");
  check(await page.locator(".catalog-cover figure").evaluate(element => getComputedStyle(element).boxShadow !== "none"), "Photographic plate has deliberate material depth");
  const album = page.getByRole("region", { name: "旅行相册" });
  const currentPhoto = album.locator(".catalog-cover-main img");
  const backPhoto = album.locator(".catalog-cover-back img");
  const next = album.getByRole("button", { name: "下一张照片" });
  check(await currentPhoto.evaluate(img => img.complete && img.naturalWidth > 0 && img.currentSrc.endsWith("-1280.webp")), "Desktop uses a decoded high-resolution cover");
  check(await backPhoto.evaluate(img => img.complete && img.naturalWidth > 0), "The exposed backing is a real loaded photo");
  const nextSource = await backPhoto.getAttribute("src");
  const expectedNextSrc = nextSource.replace("-640.webp", "-1280.webp");
  await next.click();
  await page.waitForFunction((expected) => document.querySelector(".catalog-cover-main img")?.getAttribute("src") === expected, expectedNextSrc);
  check(await currentPhoto.getAttribute("src") === expectedNextSrc, "Next reveals the backing photo at full size");
  check((await album.getByRole("link", { name: "摄影来源" }).getAttribute("href")).endsWith("#tianzi-mountain"), "Attribution follows the active photo");
  await next.press("ArrowLeft");
  await page.waitForFunction(() => document.querySelector(".catalog-cover-main img")?.getAttribute("src")?.includes("five-flower-lake"));
  check((await currentPhoto.getAttribute("src")).includes("five-flower-lake"), "Keyboard navigation returns to Five Flower Lake");
  await album.getByRole("button", { name: "上一张照片" }).click();
  await page.waitForFunction(() => document.querySelector(".catalog-cover-main img")?.getAttribute("src")?.includes("erhai-shore"));
  check((await currentPhoto.getAttribute("src")).includes("erhai-shore"), "Previous wraps from the first page to the last");
  await next.click();
  await page.waitForFunction(() => document.querySelector(".catalog-cover-main img")?.getAttribute("src")?.includes("five-flower-lake"));
  const input = page.getByRole("textbox", { name: "输入旅行需求" });
  await page.locator(".catalog-nav-primary").click();
  check(await input.evaluate(element => document.activeElement === element), "The masthead action focuses the planner");
  await page.getByRole("navigation", { name: "旅行导航" }).getByRole("button", { name: "目的地灵感", exact: true }).click();
  const destinationDialog = page.getByRole("dialog", { name: "目的地灵感", exact: true });
  await destinationDialog.waitFor();
  const nature = destinationDialog.getByRole("button", { name: "山水自然", exact: true });
  await nature.click();
  check(await nature.getAttribute("aria-pressed") === "true", "Destination filter announces the selected theme");
  await destinationDialog.locator(".destination-option").first().click();
  const ideaPreviewDialog = page.getByRole("dialog", { name: /灵感预览/ });
  await ideaPreviewDialog.waitFor();
  await ideaPreviewDialog.getByRole("button", { name: "填入规划需求" }).click();
  check(Boolean(await input.inputValue()), "Destination selection fills an editable request");
  check(createCalls === 0, "Destination selection does not submit a run");
  for (const [label, origin] of [["上海，周末走走", "从南京"], ["带长辈，慢游杭州", "从上海"], ["西安，四天文化之旅", "从北京"]]) {
    await page.getByRole("button", { name: label, exact: true }).click();
    check((await input.inputValue()).includes(origin), "Example preserves its own departure city");
    check(await input.evaluate(element => document.activeElement === element), "Example moves focus into editable demand");
  }
  check(createCalls === 0, "Examples fill the composer without automatically creating runs");
  await page.getByRole("button", { name: "上海，周末走走", exact: true }).click();
  await page.evaluate(() => document.getAnimations().forEach(animation => animation.finish()));
  const actionPalette = await page.getByRole("button", { name: "发送消息", exact: true }).evaluate(element => ({ background: getComputedStyle(element).backgroundColor, color: getComputedStyle(element).color }));
  check(actionPalette.background === "rgb(36, 88, 211)", "Ready-to-plan action uses the blue primary accent");
  const outDir = (process.env.PLAYWRIGHT_OUTPUT_DIR || "output/playwright/contracts/").replace(/[\\/]+$/, "");
  await page.screenshot({ path: `${outDir}/editorial-planning-active.png` });
  await input.fill("");
  await input.blur();
  await page.mouse.move(0, 0);
  await page.evaluate(() => document.getAnimations().forEach(animation => animation.finish()));
  const contrast = await page.evaluate(() => {
    const luminance = value => {
      const channels = value.match(/[\d.]+/g).slice(0, 3).map(Number).map(channel => { const s = channel / 255; return s <= .04045 ? s / 12.92 : ((s + .055) / 1.055) ** 2.4; });
      return channels[0] * .2126 + channels[1] * .7152 + channels[2] * .0722;
    };
    const backgroundFor = element => {
      for (let ancestor = element; ancestor; ancestor = ancestor.parentElement) {
        const color = getComputedStyle(ancestor).backgroundColor;
        const channels = color.match(/[\d.]+/g).map(Number);
        if (channels.length === 3 || channels[3] === 1) return luminance(color);
      }
      throw new Error("No opaque background found");
    };
    return [".catalog-introduction p", ".catalog-starting-points > *:nth-child(1) button", ".catalog-starting-points > *:nth-child(2) button", ".catalog-starting-points > *:nth-child(3) button", ".composer-footer", ".catalog-masthead nav button", ".catalog-footnote", ".send-button"].map(selector => {
      const element = document.querySelector(selector);
      const foreground = luminance(getComputedStyle(element).color);
      const background = backgroundFor(element);
      return (Math.max(foreground, background) + .05) / (Math.min(foreground, background) + .05);
    });
  });
  check(contrast.every(ratio => ratio >= 4.5), `Representative supporting text must meet AA contrast: ${JSON.stringify(contrast)}`);
  const sendBox = await page.getByRole("button", { name: "发送消息", exact: true }).boundingBox();
  check(sendBox.y + sendBox.height < 900, "Planning action remains in the first desktop viewport");
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.screenshot({ path: `${outDir}/editorial-home-desktop.png` });
  await page.locator("#destination-stories").scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${outDir}/editorial-inspiration-desktop.png` });
  await page.locator(".message-scroll").evaluate(element => { element.scrollTop = 0; });
  for (const width of [1024]) {
    await page.setViewportSize({ width, height: 1000 });
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Home has no horizontal overflow");
    const headingBox = await page.locator(".catalog-introduction").boundingBox();
    const imageBox = await page.locator(".catalog-cover-main").boundingBox();
    check(headingBox.x + headingBox.width <= imageBox.x + 8, "Typography and photography have separate editorial regions");
    await page.screenshot({ path: `${outDir}/editorial-home-${width}.png` });
  }
  await page.setViewportSize({ width: 1440, height: 1000 });
  const historyTrigger = page.getByRole("button", { name: "打开历史导航", exact: true });
  await historyTrigger.click();
  await page.getByRole("dialog", { name: "会话列表", exact: true }).waitFor();
  await page.keyboard.press("Escape");
  check(await historyTrigger.evaluate(element => document.activeElement === element), "History drawer restores focus to its trigger");
  await historyTrigger.click();
  await page.getByRole("button", { name: /杭州旅行 · 视觉验收/ }).click();
  const statusPill = page.locator(".apple-status-pill");
  await statusPill.waitFor();
  await statusPill.click();
  const statusPopover = page.getByRole("dialog", { name: "运行状态与更多操作" });
  await statusPopover.getByText("deepseek-chat", { exact: true }).waitFor();
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "查看行程详情", exact: true }).click();
  await page.getByRole("region", { name: "行前资料复核" }).waitFor();
  const coverageText = await page.locator('[aria-label="资料核验进度"]').innerText();
  check(coverageText.includes("完整路线清单未记录"), "Legacy itinerary does not claim missing transport coverage is complete or unnecessary");
  await page.getByRole("button", { name: "查看交通路线核验情况" }).click();
  await page.waitForFunction(() => document.querySelector('#transport-tab')?.getAttribute("aria-selected") === "true");
  check(await page.getByRole("tab", { name: "交通", exact: true }).getAttribute("aria-selected") === "true", "Coverage summary opens its corresponding transport details");
  await page.getByRole("tab", { name: "总览", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('#overview-tab')?.getAttribute("aria-selected") === "true");
  const workspacePalette = await page.evaluate(() => ({
    action: getComputedStyle(document.querySelector(".new-session")).backgroundColor,
    activeTab: getComputedStyle(document.querySelector(".inspector-tabs button.active")).color.match(/[\d.]+/g).slice(0, 3).map(Number),
  }));
  check(workspacePalette.action === "rgb(36, 88, 211)", "Trip workspace primary action follows the blue catalog accent");
  check(workspacePalette.activeTab[2] > workspacePalette.activeTab[0] && workspacePalette.activeTab[2] > workspacePalette.activeTab[1], "Trip workspace active navigation stays in the blue palette");
  await page.screenshot({ path: `${outDir}/catalog-overview-desktop.png` });
  await page.getByRole("tab", { name: "准备", exact: true }).click();
  await page.getByRole("button", { name: "加入基础清单" }).click();
  await page.screenshot({ path: `${outDir}/catalog-preparation-desktop.png` });
  await page.route("**/*.webp", route => route.abort("failed"));
  await page.goto("http://127.0.0.1:5173", { waitUntil: "domcontentloaded" });
  await page.locator(".catalog-photo-fallback").first().waitFor();
  check(await page.locator(".catalog-photo-fallback").count() >= 1, "Failed homepage photography has a visible fallback");
  check(await page.locator("img").evaluateAll(images => images.filter(image => image.complete && !image.naturalWidth).length) === 0, "Failed images do not leave broken icons");
  check(errors.length === 0, errors.join("; "));
  return { passed: true, modelCalls: 0, widths: [1440, 1024], hero, contrast };
}
