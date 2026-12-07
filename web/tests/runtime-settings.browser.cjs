async (page) => {
  const check = (condition, message) => {
    if (!condition) throw new Error(message);
  };

  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));

  let settingsGets = 0;
  let failSettingsGet = true;
  let settingsPuts = 0;
  let lastSavedPayload = null;
  let testLlmCalls = [];

  let currentSettings = {
    revision: "initial",
    desktop_mode: false,
    editable: true,
    llm: {
      default_profile: "ollama-local",
      fallback_enabled: true,
      profiles: [
        {
          id: "ollama-local",
          label: "本地 Ollama",
          provider: "ollama",
          model: "qwen3.5:4b-64k",
          base_url: "http://127.0.0.1:11434",
          enabled: true,
          builtin: true,
          configured: true,
          api_key_configured: false,
        },
        {
          id: "deepseek-chat",
          label: "DeepSeek Chat",
          provider: "openai_compat",
          model: "deepseek-chat",
          base_url: "https://api.deepseek.com/v1",
          enabled: false,
          builtin: true,
          configured: false,
          api_key_configured: false,
        },
      ],
    },
    tools: {
      amap: {
        enabled: true,
        api_key_configured: true,
        js_api_key_configured: false,
        js_security_code_configured: false,
      },
      guide_search: {
        enabled: true,
        bocha_api_key_configured: false,
        tavily_api_key_configured: false,
      },
      flyai: { enabled: false, api_key_configured: false },
      rollinggo: {
        enabled: false,
        url: "https://mcp.rollinggo.cn/mcp",
        api_key_configured: false,
      },
      amadeus: {
        enabled: false,
        environment: "test",
        api_key_configured: false,
        api_secret_configured: false,
      },
      open_meteo: { enabled: true, api_url: "" },
      rail: { enabled: true },
      osm: { enabled: true },
      rednote: { enabled: false, cdp_endpoint: "" },
      diandian: { enabled: false, profile: "" },
    },
  };

  let currentModels = {
    default_profile: "deepseek-chat",
    models: [
      {
        id: "deepseek-chat",
        label: "DeepSeek Chat",
        model: "deepseek-chat",
        configured: false,
      },
      {
        id: "ollama-local",
        label: "本地 Ollama",
        model: "qwen3.5:4b-64k",
        configured: true,
      },
    ],
  };

  let releaseModels;
  const modelsGate = new Promise((resolve) => {
    releaseModels = resolve;
  });

  await page.context().route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    const json = (body, status = 200) =>
      route.fulfill({
        status,
        contentType: "application/json",
        body: JSON.stringify(body),
      });

    if (path === "/api/models") {
      await modelsGate;
      return json(currentModels);
    }
    if (path === "/api/sessions") {
      return json({ sessions: [] });
    }
    if (path === "/api/capabilities") {
      const profileId = url.searchParams.get("profile_id") || "";
      const isOllama = profileId === "ollama-local";
      return json({
        checked_at: "2026-12-01T09:00:00Z",
        modules: [
          {
            id: "ollama",
            label: "Ollama 本地模型",
            configured: isOllama,
            reachable: isOllama ? true : null,
            status: isOllama ? "ready" : "unknown",
            reason: isOllama
              ? "Ollama 服务可用"
              : "当前选择的是云端模型，无需检查 Ollama。",
            last_checked: "2026-12-01T09:00:00Z",
            details: isOllama ? { model: "qwen3.5:4b-64k", context_length: 65536 } : {},
          },
        ],
      });
    }
    if (path === "/api/memories") {
      return json({ memories: [] });
    }
    if (path === "/api/usage/summary") {
      return json({
        total_runs: 0,
        runs_with_usage: 0,
        total_prompt_tokens: 0,
        total_completion_tokens: 0,
        total_cached_tokens: 0,
        total_tokens: 0,
        cache_hit_rate: 0,
        estimated_cost_cny: 0,
        pricing_note: "",
        by_model: [],
        recent_runs: [],
      });
    }
    if (path === "/api/settings" && request.method() === "GET") {
      settingsGets += 1;
      if (failSettingsGet) {
        return json({ error: { code: "SETTINGS_TEMP", message: "模拟配置读取失败" } }, 500);
      }
      return json(currentSettings);
    }
    if (path === "/api/settings/test-llm" && request.method() === "POST") {
      const body = request.postDataJSON();
      testLlmCalls.push(body);
      return json({
        ok: true,
        latency_ms: 42,
        message: "接口连通成功（42 ms）。",
      });
    }
    if (path === "/api/settings" && request.method() === "PUT") {
      settingsPuts += 1;
      const body = request.postDataJSON();
      if (body.revision !== currentSettings.revision) {
        return json({ error: { code: "SETTINGS_CONFLICT", message: "配置已在其他窗口更新，请重新打开设置后再编辑。" } }, 409);
      }
      lastSavedPayload = body;
      const nextProfiles = currentSettings.llm.profiles.map((profile) => {
        const incoming = body.llm.profiles.find((p) => p.id === profile.id);
        if (!incoming) return profile;
        const hasNewKey = Boolean(incoming.api_key);
        const keyConfigured = incoming.clear_api_key
          ? false
          : hasNewKey || profile.api_key_configured;
        return {
          ...profile,
          label: incoming.label,
          model: incoming.model,
          base_url: incoming.base_url,
          enabled: incoming.enabled,
          api_key_configured: keyConfigured,
          configured:
            profile.provider === "ollama"
              ? Boolean(incoming.model && incoming.base_url)
              : Boolean(incoming.model && incoming.base_url && keyConfigured),
        };
      });
      currentSettings = {
        ...currentSettings,
        revision: `revision-${settingsPuts}`,
        llm: {
          default_profile: body.llm.default_profile,
          fallback_enabled: body.llm.fallback_enabled,
          profiles: nextProfiles,
        },
      };
      currentModels = {
        default_profile: body.llm.default_profile,
        models: nextProfiles
          .filter((p) => p.enabled)
          .map((p) => ({
            id: p.id,
            label: p.label,
            model: p.model,
            configured: p.configured,
          })),
      };
      return json({
        settings: currentSettings,
        default_profile: currentModels.default_profile,
        models: currentModels.models,
        tools_activation: "deferred",
      });
    }
    return json({ ok: true });
  });

  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("http://127.0.0.1:5173");

  // Before /api/models resolves: shows modelLabel ("后端默认模型") & loading text.
  await page.locator(".composer-settings").getByText("后端默认模型").waitFor();
  await page.locator("#composer-guidance").getByText("正在载入模型…").waitFor();

  releaseModels();

  // Unconfigured default model shows warning and "去配置" link-button.
  const guidance = page.locator("#composer-guidance");
  await guidance.getByText("所选模型未配置").waitFor();
  check(
    await guidance.evaluate((el) => el.classList.contains("composer-warning")),
    "Unconfigured model guidance should use composer-warning class",
  );
  await guidance.getByRole("button", { name: "去配置" }).click();

  const dialog = page.getByRole("dialog", { name: "规划设置" });
  await dialog.waitFor();

  // Cloud model must NOT show Ollama stats ("实际上下文未知").
  await dialog.getByText("当前选择的是云端模型，无需检查 Ollama。").waitFor();
  check(
    (await dialog.getByText("实际上下文未知").count()) === 0,
    "Cloud model should not show Ollama context facts",
  );

  // HTTP 500 on /api/settings shows inline error + retry button, then recovers.
  const loadAlert = dialog.locator(".runtime-load-error");
  await loadAlert.getByText("模拟配置读取失败").waitFor();
  failSettingsGet = false;
  await loadAlert.getByRole("button", { name: "重试" }).click();

  const runtimePanel = dialog.getByRole("region", { name: "模型与外部工具自行配置" });
  await runtimePanel.waitFor();

  // Collapsed ExpandableCard body must be inert and visibility: hidden.
  const llmCard = runtimePanel.locator(".expandable-card").first();
  const llmCardBody = llmCard.locator(".expandable-card-body");
  check(
    (await llmCardBody.getAttribute("aria-hidden")) === "true",
    "LLM ExpandableCard should start collapsed when an enabled model is configured",
  );
  check(
    await llmCardBody.evaluate(
      (el) => el.hasAttribute("inert") && getComputedStyle(el).visibility === "hidden",
    ),
    "Collapsed ExpandableCard body must be inert and visibility: hidden",
  );

  // Expand LLM & Tools sections.
  await llmCard.locator(".expandable-card-head").click();
  await runtimePanel.locator(".expandable-card").nth(1).locator(".expandable-card-head").click();

  const otherPage = await page.context().newPage();
  await otherPage.goto("http://127.0.0.1:5173");
  await otherPage.getByRole("button", { name: "设置", exact: true }).click();
  const otherPanel = otherPage.getByRole("region", { name: "模型与外部工具自行配置" });
  await otherPanel.locator(".expandable-card").nth(1).locator(".expandable-card-head").click();
  const otherWeather = otherPanel.getByRole("checkbox", { name: "Open-Meteo 天气预报" });
  await otherWeather.uncheck();

  // Last enabled model checkbox must be disabled when only 1 model is enabled.
  const ollamaCard = runtimePanel.locator(".runtime-model-card").nth(0);
  const ollamaCheckbox = ollamaCard.locator('input[type="checkbox"]').first();
  check(
    await ollamaCheckbox.isDisabled(),
    "Last enabled model checkbox must be disabled",
  );

  // P1-3 SecretInputRow clear button on unconfigured draft clears value without marking cleared.
  const deepseekCard = runtimePanel.locator(".runtime-model-card").nth(1);
  const deepseekKeyInput = deepseekCard.locator("#llm-key-deepseek-chat");
  await deepseekKeyInput.fill("sk-test-draft-001");
  await deepseekCard.getByText("待保存新值").waitFor();
  await deepseekCard.getByRole("button", { name: "清除" }).click();
  check(
    (await deepseekKeyInput.inputValue()) === "",
    "Clicking clear with draft text should clear the input",
  );
  await deepseekCard.getByText("未填写").waitFor();
  check(
    (await deepseekCard.getByText("待清除").count()) === 0,
    "Clearing an unsaved draft must not mark secret as 待清除",
  );

  // P1-3 SecretInputRow on configured tool secret: clears draft first, then toggles 待清除/undo.
  const amapKeyInput = runtimePanel.locator("#tool-amap-key");
  const amapField = amapKeyInput.locator("xpath=ancestor::div[contains(@class,'runtime-field')]");
  await amapKeyInput.fill("test-amap-draft");
  await amapField.getByText("待保存新值").waitFor();
  await amapField.getByRole("button", { name: "清除" }).click();
  check((await amapKeyInput.inputValue()) === "", "Tool draft secret should clear to empty");
  await amapField.getByText("已保存").waitFor();
  await amapField.getByRole("button", { name: "清除" }).click();
  await amapField.getByText("待清除").waitFor();
  await amapField.getByRole("button", { name: "已标记清除" }).click();
  await amapField.getByText("已保存").waitFor();

  // Enable DeepSeek and verify client-side validation + probe + stale test status clear.
  await deepseekCard.locator('input[type="checkbox"]').first().check();
  const deepseekModelInput = deepseekCard.locator("#llm-model-deepseek-chat");
  const deepseekUrlInput = deepseekCard.locator("#llm-url-deepseek-chat");

  await deepseekModelInput.fill("");
  await runtimePanel.getByRole("button", { name: "保存配置", exact: true }).click();
  await runtimePanel.locator(".runtime-save-error").getByText("DeepSeek Chat").waitFor();
  check(settingsPuts === 0, "Invalid empty model must not submit PUT /api/settings");

  await deepseekModelInput.fill("deepseek-chat");
  await deepseekUrlInput.fill("not-a-valid-url");
  await runtimePanel.getByRole("button", { name: "保存配置", exact: true }).click();
  await runtimePanel.locator(".runtime-save-error").getByText("http://").waitFor();
  check(settingsPuts === 0, "Invalid URL must not submit PUT /api/settings");

  await deepseekUrlInput.fill("https://api.deepseek.com/v1");
  await deepseekKeyInput.fill("sk-test-valid-123456");

  // Run connectivity probe.
  await deepseekCard.getByRole("button", { name: "测试连通" }).click();
  await deepseekCard.getByText("接口连通成功（42 ms）。").waitFor();
  check(testLlmCalls.length === 1, "Expected 1 test-llm call");

  // Changing profile field clears stale test status.
  await deepseekModelInput.fill("deepseek-reasoner");
  check(
    (await deepseekCard.getByText("接口连通成功（42 ms）。").count()) === 0,
    "Editing profile must clear stale test status",
  );

  // Set DeepSeek as default and save; active model selector must switch to defaultProfile.
  await deepseekCard.getByRole("button", { name: "设为默认" }).click();
  await runtimePanel.getByRole("button", { name: "保存配置", exact: true }).click();
  await page.getByText("配置已保存，工具设置等待生效").waitFor();
  await page.getByText("正在运行的任务结束后，后续查询将使用新工具设置。").waitFor();
  const toastStack = page.locator("section.toast-stack[popover='manual']");
  await toastStack.waitFor();
  check(
    await toastStack.evaluate((el) => el.matches(":popover-open")),
    "ToastStack must render in top layer (:popover-open) above SettingsDialog",
  );
  check(settingsPuts === 1, "Expected 1 PUT /api/settings call");
  check(
    lastSavedPayload.llm.default_profile === "deepseek-chat",
    "Saved default_profile should be deepseek-chat",
  );
  check(
    (await dialog.getByRole("combobox", { name: "选择本次使用的模型" }).inputValue()) ===
      "deepseek-chat",
    "Settings model selector should switch to new defaultProfile",
  );
  await otherPanel.getByRole("button", { name: "保存配置", exact: true }).click();
  await otherPanel.getByRole("alert").filter({ hasText: "配置已在其他窗口更新" }).waitFor();
  check(!(await otherWeather.isChecked()), "A stale save must preserve the second window's draft");
  check(currentSettings.llm.default_profile === "deepseek-chat" && currentSettings.tools.open_meteo.enabled, "The stale save must leave the first model and weather setting on the server");
  await otherPage.close();

  // Marking the now-configured key as cleared and clicking probe warns inline instead of calling test-llm.
  await deepseekCard.getByRole("button", { name: "清除" }).click();
  await deepseekCard.getByText("待清除").waitFor();
  await deepseekCard.getByRole("button", { name: "测试连通" }).click();
  await deepseekCard.getByText("已标记清除 API Key").waitFor();
  check(testLlmCalls.length === 1, "Probe must not call backend when key is marked cleared");
  await deepseekCard.getByRole("button", { name: "已标记清除" }).click();

  // P1 #13 & P2 #9: URL origin change shows warning badge, blocks probe, enables dirty/discard guard.
  const resetBtn = runtimePanel.getByRole("button", { name: "重置修改" });
  check(await resetBtn.isDisabled(), "Reset button must be disabled when settings are clean");

  await deepseekUrlInput.fill("https://other-provider.example.invalid/v1");
  await deepseekCard.getByText("域名已变，需重填").waitFor();
  await runtimePanel.getByText("有未保存修改").waitFor();
  check(!(await resetBtn.isDisabled()), "Reset button must enable when draft is dirty");

  await deepseekCard.getByRole("button", { name: "测试连通" }).click();
  await deepseekCard.getByText("Base URL 域名已变更").waitFor();
  check(testLlmCalls.length === 1, "Probe must block cross-origin reuse before hitting backend");

  // P2 #11: Clearing Base URL on openai_compat blocks probe inline without calling backend.
  await deepseekUrlInput.fill("");
  await deepseekCard.getByRole("button", { name: "测试连通" }).click();
  await deepseekCard.getByText("请先填写有效的 http:// 或 https:// API 地址后再测试连通。").waitFor();
  check(testLlmCalls.length === 1, "Probe must block empty openai_compat base_url");
  await deepseekUrlInput.fill("https://other-provider.example.invalid/v1");

  // P0 #1 + P1 #6: Dirty-close via button, header X, Escape, and backdrop all keep dialog visible (opacity 1),
  // sticky-top alert visible, and never wedge subsequent closes.
  await dialog.getByRole("button", { name: "完成设置" }).click();
  const discardAlert = dialog.getByRole("alert").filter({ hasText: "确定放弃并关闭吗" });
  await discardAlert.waitFor();
  const alertBox = await discardAlert.boundingBox();
  check(Boolean(alertBox && alertBox.y >= 0 && alertBox.y < 360), "Sticky discard alert must be visible near dialog top");
  check(
    await dialog.evaluate((el) => getComputedStyle(el).opacity === "1"),
    "Dirty close guard must keep dialog at full opacity",
  );
  await discardAlert.getByRole("button", { name: "继续编辑" }).click();
  check((await discardAlert.count()) === 0, "Continue editing must dismiss confirmation");

  await dialog.getByRole("button", { name: "关闭规划设置" }).click();
  await discardAlert.waitFor();
  check(
    await dialog.evaluate((el) => getComputedStyle(el).opacity === "1"),
    "Header X click while dirty must not leave dialog faded out",
  );
  await discardAlert.getByRole("button", { name: "继续编辑" }).click();

  await page.keyboard.press("Escape");
  await discardAlert.waitFor();
  await discardAlert.getByRole("button", { name: "继续编辑" }).click();

  // Simulated backdrop click (target === currentTarget on dialog element)
  await dialog.evaluate((el) => el.dispatchEvent(new MouseEvent("click", { bubbles: true })));
  await discardAlert.waitFor();
  await discardAlert.getByRole("button", { name: "继续编辑" }).click();

  // P1 #18: Ctrl+K must not bypass dirty SettingsDialog.
  await deepseekUrlInput.fill("https://other-provider.example.invalid/v1");
  await page.keyboard.press("Control+k");
  check(
    (await page.getByRole("dialog", { name: "全局命令面板" }).count()) === 0,
    "Ctrl+K must not open CommandPalette while SettingsDialog is open",
  );
  await resetBtn.click();
  check(await resetBtn.isDisabled(), "Reset button must return to disabled after reverting draft");

  await dialog.getByRole("button", { name: "关闭规划设置" }).click();
  await page.locator(".workbench-dialog").waitFor({ state: "detached" });
  await page.locator(".composer-settings").getByText("DeepSeek Chat").waitFor();
  await page.locator("#composer-guidance").getByText("Enter 发送，Shift + Enter 换行").waitFor();

  check(pageErrors.length === 0, `Unexpected page errors: ${pageErrors.join("; ")}`);
  return { passed: true, settingsGets, settingsPuts, testLlmCalls: testLlmCalls.length };
}
