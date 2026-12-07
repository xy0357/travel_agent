import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Eye, EyeOff, Plus, RotateCcw, Save, Trash2, Wifi } from "lucide-react";
import { api, ApiError, safeHttpUrl } from "../lib/api";
import type {
  LlmTestResponse,
  ModelOption,
  RuntimeLlmProfile,
  RuntimeSettingsResponse,
  RuntimeSettingsUpdatePayload,
  RuntimeToolsConfig,
} from "../lib/api";
import { pushToast } from "../lib/motionPrimitives";
import { ExpandableCard } from "./motion";

const DEFAULT_ROLLINGGO_URL = "https://mcp.rollinggo.cn/mcp";

interface SecretInputRowProps {
  id: string;
  label: string;
  configured: boolean;
  value: string;
  cleared: boolean;
  visible: boolean;
  originChanged?: boolean;
  placeholder?: string;
  onChange: (next: string) => void;
  onToggleVisible: () => void;
  onClear: () => void;
}

function SecretInputRow({
  id,
  label,
  configured,
  value,
  cleared,
  visible,
  originChanged = false,
  placeholder,
  onChange,
  onToggleVisible,
  onClear,
}: SecretInputRowProps) {
  const needsReenter = originChanged && !cleared && !value.trim();
  const statusText = cleared
    ? "待清除"
    : value.trim()
      ? "待保存新值"
      : needsReenter
        ? "域名已变，需重填"
        : configured
          ? "已保存"
          : "未填写";
  const statusTone =
    cleared || needsReenter
      ? "is-warn"
      : value.trim() || configured
        ? "is-ready"
        : "is-empty";
  return (
    <div className="runtime-field">
      <div className="runtime-field-head">
        <label htmlFor={id}>{label}</label>
        <span className={`runtime-secret-pill ${statusTone}`}>{statusText}</span>
      </div>
      <div className="runtime-secret-row">
        <input
          id={id}
          type={visible ? "text" : "password"}
          autoComplete="off"
          spellCheck={false}
          value={value}
          placeholder={
            needsReenter
              ? "URL 域名已变更，请填写新 Key；留空保存将清除旧 Key"
              : configured && !cleared
                ? "已保存（留空则保持不变）"
                : placeholder ?? "粘贴 API Key / 密钥"
          }
          onChange={(event) => onChange(event.target.value)}
        />
        <button
          type="button"
          className="runtime-icon-btn"
          aria-label={visible ? `隐藏${label}` : `显示${label}`}
          onClick={onToggleVisible}
          title={visible ? "隐藏" : "显示"}
        >
          {visible ? <EyeOff size={15} /> : <Eye size={15} />}
        </button>
        {Boolean(configured || cleared || value.trim()) && (
          <button
            type="button"
            className="runtime-clear-btn"
            aria-pressed={cleared}
            title={cleared ? "点击撤销清除" : undefined}
            onClick={onClear}
          >
            {cleared ? "已标记清除" : "清除"}
          </button>
        )}
      </div>
    </div>
  );
}

const REQUIRED_TOOL_KEYS: Array<keyof RuntimeToolsConfig> = [
  "amap",
  "guide_search",
  "flyai",
  "rollinggo",
  "amadeus",
  "open_meteo",
  "rail",
  "osm",
  "rednote",
  "diandian",
];

function isValidRuntimeSettings(data: unknown): data is RuntimeSettingsResponse {
  if (!data || typeof data !== "object") return false;
  const candidate = data as Record<string, unknown>;
  if (candidate.editable === false) return false;
  const llm = candidate.llm;
  const tools = candidate.tools;
  if (
    !llm ||
    typeof llm !== "object" ||
    !Array.isArray((llm as { profiles?: unknown }).profiles)
  ) {
    return false;
  }
  if (!tools || typeof tools !== "object") return false;
  return REQUIRED_TOOL_KEYS.every((key) => {
    const entry = (tools as Record<string, unknown>)[key];
    return Boolean(entry && typeof entry === "object");
  });
}

function urlOrigin(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return "";
  try {
    const parsed = new URL(trimmed);
    const host = parsed.hostname.replace(/\.+$/, "").toLowerCase();
    if (!host || (parsed.protocol !== "http:" && parsed.protocol !== "https:")) {
      return "";
    }
    return `${parsed.protocol}//${host}${parsed.port ? `:${parsed.port}` : ""}`;
  } catch {
    return "";
  }
}

function isValidHttpUrl(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed || /\s/.test(trimmed)) return false;
  return Boolean(safeHttpUrl(trimmed));
}

function validateRuntimeDraft(draft: RuntimeSettingsResponse): string | null {
  if (!draft.llm.profiles.some((profile) => profile.enabled)) {
    return "请至少保留一个已启用的模型档案。";
  }
  for (const profile of draft.llm.profiles) {
    const displayName = profile.label.trim() || profile.id;
    if (!profile.model.trim()) {
      return `模型「${displayName}」的模型名称不能为空。`;
    }
    if (profile.base_url.trim() && !isValidHttpUrl(profile.base_url)) {
      return `模型「${displayName}」的 API 地址必须是有效的 http:// 或 https:// 地址。`;
    }
  }
  const optionalToolUrls: Array<[string, string]> = [
    [draft.tools.rollinggo.url, "RollingGo MCP URL"],
    [draft.tools.open_meteo.api_url, "自定义 Open-Meteo URL"],
    [draft.tools.rednote.cdp_endpoint, "REDNOTE_CDP_ENDPOINT"],
  ];
  for (const [value, label] of optionalToolUrls) {
    if (value.trim() && !isValidHttpUrl(value)) {
      return `${label} 必须是有效的 http:// 或 https:// 地址。`;
    }
  }
  return null;
}

function cloneSettings(source: RuntimeSettingsResponse): RuntimeSettingsResponse {
  return JSON.parse(JSON.stringify(source)) as RuntimeSettingsResponse;
}

export function RuntimeConfigPanel({
  onSaved,
  onDirtyChange,
  onBusyChange,
}: {
  onSaved: (result: {
    defaultProfile: string;
    defaultChanged: boolean;
    models: ModelOption[];
  }) => void;
  onDirtyChange?: (dirty: boolean) => void;
  onBusyChange?: (busy: boolean) => void;
}) {
  const [snapshot, setSnapshot] = useState<RuntimeSettingsResponse | null>(null);
  const [draft, setDraft] = useState<RuntimeSettingsResponse | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState("");
  const [hasVersionConflict, setHasVersionConflict] = useState(false);
  const mountedRef = useRef(true);
  const requestIdRef = useRef(0);
  const probeSeqRef = useRef<Record<string, number>>({});

  const bumpProbeSeq = useCallback((profileId?: string) => {
    if (!profileId) {
      for (const id of Object.keys(probeSeqRef.current)) {
        probeSeqRef.current[id] = (probeSeqRef.current[id] ?? 0) + 1;
      }
      return 0;
    }
    const next = (probeSeqRef.current[profileId] ?? 0) + 1;
    probeSeqRef.current[profileId] = next;
    return next;
  }, []);

  const [llmKeyInputs, setLlmKeyInputs] = useState<Record<string, string>>({});
  const [llmClearKeys, setLlmClearKeys] = useState<Record<string, boolean>>({});
  const [showLlmKeys, setShowLlmKeys] = useState<Record<string, boolean>>({});
  const [testStates, setTestStates] = useState<
    Record<string, { loading: boolean; result?: LlmTestResponse; error?: string }>
  >({});

  const [toolSecrets, setToolSecrets] = useState<Record<string, string>>({});
  const [toolClearSecrets, setToolClearSecrets] = useState<Record<string, boolean>>({});
  const [showToolSecrets, setShowToolSecrets] = useState<Record<string, boolean>>({});

  const resetBuffers = useCallback((base: RuntimeSettingsResponse) => {
    bumpProbeSeq();
    setDraft(cloneSettings(base));
    setLlmKeyInputs({});
    setLlmClearKeys({});
    setShowLlmKeys({});
    setTestStates({});
    setToolSecrets({});
    setToolClearSecrets({});
    setShowToolSecrets({});
    setSaveError("");
    setHasVersionConflict(false);
  }, []);

  const loadSettings = useCallback(async () => {
    const requestId = ++requestIdRef.current;
    setLoading(true);
    setUnavailable(false);
    try {
      const data = await api.getRuntimeSettings();
      if (!mountedRef.current || requestId !== requestIdRef.current) return;
      if (!isValidRuntimeSettings(data)) {
        setLoadError("");
        setUnavailable(true);
        return;
      }
      setLoadError("");
      setSnapshot(data);
      resetBuffers(data);
    } catch (error) {
      if (!mountedRef.current || requestId !== requestIdRef.current) return;
      // Silently hide when backend doesn't expose /api/settings (e.g. public mode or mocked tests).
      if (error instanceof ApiError && (error.status === 403 || error.status === 404)) {
        setUnavailable(true);
        return;
      }
      setLoadError(
        error instanceof ApiError
          ? error.message
          : "无法读取运行配置，请确认后端服务正在运行。",
      );
    } finally {
      if (mountedRef.current && requestId === requestIdRef.current) {
        setLoading(false);
      }
    }
  }, [resetBuffers]);

  useEffect(() => {
    mountedRef.current = true;
    void loadSettings();
    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
    };
  }, [loadSettings]);

  const isDirty = useMemo(() => {
    if (!snapshot || !draft) return false;
    if (JSON.stringify(draft) !== JSON.stringify(snapshot)) return true;
    if (Object.values(llmKeyInputs).some((v) => v.trim().length > 0)) return true;
    if (Object.values(llmClearKeys).some(Boolean)) return true;
    if (Object.values(toolSecrets).some((v) => v.trim().length > 0)) return true;
    if (Object.values(toolClearSecrets).some(Boolean)) return true;
    return false;
  }, [snapshot, draft, llmKeyInputs, llmClearKeys, toolSecrets, toolClearSecrets]);

  useEffect(() => {
    onDirtyChange?.(isDirty);
  }, [isDirty, onDirtyChange]);

  useEffect(() => {
    onBusyChange?.(saving);
  }, [saving, onBusyChange]);

  useEffect(() => {
    return () => {
      onDirtyChange?.(false);
      onBusyChange?.(false);
    };
  }, [onDirtyChange, onBusyChange]);

  if (unavailable) {
    return null;
  }

  if (loadError && !draft) {
    return (
      <section className="runtime-config-panel" aria-label="模型与外部工具自行配置">
        <div className="runtime-load-error" role="alert">
          <span>{loadError}</span>
          <button
            type="button"
            className="runtime-reset-btn"
            disabled={loading}
            onClick={() => void loadSettings()}
          >
            <RotateCcw size={14} />
            {loading ? "正在重试…" : "重试"}
          </button>
        </div>
      </section>
    );
  }

  if (!draft) {
    return null;
  }

  const clearProfileTestState = (profileId: string) => {
    bumpProbeSeq(profileId);
    setTestStates((prev) => {
      if (!(profileId in prev)) return prev;
      const next = { ...prev };
      delete next[profileId];
      return next;
    });
  };

  const updateProfile = (profileId: string, patch: Partial<RuntimeLlmProfile>) => {
    clearProfileTestState(profileId);
    setDraft((prev) => {
      if (!prev) return prev;
      if (patch.enabled === false) {
        const otherEnabled = prev.llm.profiles.some(
          (item) => item.id !== profileId && item.enabled,
        );
        if (!otherEnabled) {
          return prev;
        }
      }
      const profiles = prev.llm.profiles.map((item) =>
        item.id === profileId ? { ...item, ...patch } : item,
      );
      let defaultProfile = prev.llm.default_profile;
      const selectedStillEnabled = profiles.some(
        (item) => item.id === defaultProfile && item.enabled,
      );
      if (!selectedStillEnabled) {
        defaultProfile = profiles.find((item) => item.enabled)?.id ?? defaultProfile;
      }
      return {
        ...prev,
        llm: { ...prev.llm, default_profile: defaultProfile, profiles },
      };
    });
  };

  const addCustomProfile = () => {
    setDraft((prev) => {
      if (!prev) return prev;
      const existingIds = new Set(prev.llm.profiles.map((p) => p.id));
      let index = prev.llm.profiles.length + 1;
      let nextId = `custom-llm-${index}`;
      while (existingIds.has(nextId)) {
        index += 1;
        nextId = `custom-llm-${index}`;
      }
      const nextProfile: RuntimeLlmProfile = {
        id: nextId,
        label: `自定义模型 ${index}`,
        provider: "openai_compat",
        model: "",
        base_url: "",
        enabled: true,
        builtin: false,
        configured: false,
        api_key_configured: false,
      };
      return {
        ...prev,
        llm: {
          ...prev.llm,
          profiles: [...prev.llm.profiles, nextProfile],
        },
      };
    });
  };

  const removeCustomProfile = (profileId: string) => {
    clearProfileTestState(profileId);
    setDraft((prev) => {
      if (!prev || prev.llm.profiles.length <= 1) return prev;
      let remaining = prev.llm.profiles.filter((item) => item.id !== profileId);
      if (!remaining.some((item) => item.enabled) && remaining[0]) {
        remaining = remaining.map((item, idx) =>
          idx === 0 ? { ...item, enabled: true } : item,
        );
      }
      const nextDefault =
        prev.llm.default_profile === profileId ||
        !remaining.some((item) => item.id === prev.llm.default_profile && item.enabled)
          ? remaining.find((item) => item.enabled)?.id ?? remaining[0]?.id ?? ""
          : prev.llm.default_profile;
      return {
        ...prev,
        llm: { ...prev.llm, default_profile: nextDefault, profiles: remaining },
      };
    });
    setLlmKeyInputs((prev) => {
      const next = { ...prev };
      delete next[profileId];
      return next;
    });
    setLlmClearKeys((prev) => {
      const next = { ...prev };
      delete next[profileId];
      return next;
    });
    setShowLlmKeys((prev) => {
      const next = { ...prev };
      delete next[profileId];
      return next;
    });
  };

  const updateTool = <K extends keyof RuntimeToolsConfig>(
    toolId: K,
    patch: Partial<RuntimeToolsConfig[K]>,
  ) => {
    setDraft((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        tools: {
          ...prev.tools,
          [toolId]: { ...prev.tools[toolId], ...patch },
        },
      };
    });
  };

  const clearLlmKey = (profile: RuntimeLlmProfile) => {
    clearProfileTestState(profile.id);
    const current = (llmKeyInputs[profile.id] ?? "").trim();
    if (current) {
      setLlmKeyInputs((prev) => ({ ...prev, [profile.id]: "" }));
      return;
    }
    if (profile.api_key_configured) {
      setLlmKeyInputs((prev) => ({ ...prev, [profile.id]: "" }));
      setLlmClearKeys((prev) => ({
        ...prev,
        [profile.id]: !prev[profile.id],
      }));
    }
  };

  const setSecretBuffer = (key: string, value: string) => {
    setToolSecrets((prev) => ({ ...prev, [key]: value }));
    if (value.trim()) {
      setToolClearSecrets((prev) => ({ ...prev, [key]: false }));
    }
  };

  const toggleClearSecret = (key: string, configured: boolean) => {
    const current = (toolSecrets[key] ?? "").trim();
    if (current) {
      setToolSecrets((prev) => ({ ...prev, [key]: "" }));
      return;
    }
    if (configured) {
      setToolSecrets((prev) => ({ ...prev, [key]: "" }));
      setToolClearSecrets((prev) => ({ ...prev, [key]: !prev[key] }));
    }
  };

  const toggleSecretVisible = (key: string) => {
    setShowToolSecrets((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const hasProfileOriginChanged = (profile: RuntimeLlmProfile): boolean => {
    const snapProfile = snapshot?.llm.profiles.find((item) => item.id === profile.id);
    if (
      !snapProfile ||
      snapProfile.provider !== "openai_compat" ||
      !snapProfile.api_key_configured ||
      profile.provider !== "openai_compat"
    ) {
      return false;
    }
    const prevOrigin = urlOrigin(snapProfile.base_url);
    const nextUrl = profile.base_url.trim();
    if (!nextUrl) {
      if (snapProfile.builtin) {
        const defaultOrigin = urlOrigin(snapProfile.default_base_url ?? "");
        return Boolean(prevOrigin) && defaultOrigin !== prevOrigin;
      }
      return Boolean(prevOrigin);
    }
    const nextOrigin = urlOrigin(nextUrl);
    return Boolean(nextOrigin) && nextOrigin !== prevOrigin;
  };

  const runLlmProbe = async (profile: RuntimeLlmProfile) => {
    const typedKey = (llmKeyInputs[profile.id] ?? "").trim();
    const effectiveBaseUrl =
      profile.base_url.trim() ||
      (profile.builtin ? (profile.default_base_url ?? "").trim() : "");
    if (profile.provider === "openai_compat" && !effectiveBaseUrl) {
      setTestStates((prev) => ({
        ...prev,
        [profile.id]: {
          loading: false,
          error: "请先填写有效的 http:// 或 https:// API 地址后再测试连通。",
        },
      }));
      return;
    }
    if (profile.provider === "openai_compat" && llmClearKeys[profile.id] && !typedKey) {
      setTestStates((prev) => ({
        ...prev,
        [profile.id]: {
          loading: false,
          error: "已标记清除 API Key，请先填写新 Key 或取消清除后再测试。",
        },
      }));
      return;
    }
    if (hasProfileOriginChanged(profile) && !typedKey) {
      setTestStates((prev) => ({
        ...prev,
        [profile.id]: {
          loading: false,
          error: "Base URL 域名已变更，请先输入新域名对应的 API Key 再测试连通。",
        },
      }));
      return;
    }
    if (profile.base_url.trim() && !isValidHttpUrl(profile.base_url)) {
      setTestStates((prev) => ({
        ...prev,
        [profile.id]: {
          loading: false,
          error: "请填写有效的 http:// 或 https:// API 地址。",
        },
      }));
      return;
    }
    const probeSeq = bumpProbeSeq(profile.id);
    setTestStates((prev) => ({ ...prev, [profile.id]: { loading: true } }));
    try {
      const result = await api.testLlmConnection({
        profile_id: profile.id,
        provider: profile.provider,
        base_url: profile.base_url,
        model: profile.model,
        ...(typedKey ? { api_key: typedKey } : {}),
      });
      if (!mountedRef.current || probeSeqRef.current[profile.id] !== probeSeq) return;
      setTestStates((prev) => ({
        ...prev,
        [profile.id]: { loading: false, result },
      }));
    } catch (error) {
      if (!mountedRef.current || probeSeqRef.current[profile.id] !== probeSeq) return;
      const message =
        error instanceof ApiError
          ? error.message
          : "测试失败，请确认后端服务正在运行。";
      setTestStates((prev) => ({
        ...prev,
        [profile.id]: { loading: false, error: message },
      }));
    }
  };

  const handleSave = async () => {
    const validationError = validateRuntimeDraft(draft);
    if (validationError) {
      setSaveError(validationError);
      return;
    }
    setSaving(true);
    setSaveError("");
    setHasVersionConflict(false);
    try {
      const payload: RuntimeSettingsUpdatePayload = {
        revision: snapshot?.revision,
        llm: {
          default_profile: draft.llm.default_profile,
          fallback_enabled: draft.llm.fallback_enabled,
          profiles: draft.llm.profiles.map((profile) => {
            const rawKey = (llmKeyInputs[profile.id] ?? "").trim();
            return {
              id: profile.id,
              label: profile.label,
              provider: profile.provider,
              model: profile.model,
              base_url: profile.base_url,
              enabled: profile.enabled,
              ...(rawKey ? { api_key: rawKey } : {}),
              ...(llmClearKeys[profile.id] ? { clear_api_key: true } : {}),
            };
          }),
        },
        tools: {
          amap: {
            enabled: draft.tools.amap.enabled,
            ...(toolSecrets["amap.api_key"]?.trim()
              ? { api_key: toolSecrets["amap.api_key"].trim() }
              : {}),
            ...(toolClearSecrets["amap.api_key"] ? { clear_api_key: true } : {}),
            ...(toolSecrets["amap.js_api_key"]?.trim()
              ? { js_api_key: toolSecrets["amap.js_api_key"].trim() }
              : {}),
            ...(toolClearSecrets["amap.js_api_key"]
              ? { clear_js_api_key: true }
              : {}),
            ...(toolSecrets["amap.js_security_code"]?.trim()
              ? { js_security_code: toolSecrets["amap.js_security_code"].trim() }
              : {}),
            ...(toolClearSecrets["amap.js_security_code"]
              ? { clear_js_security_code: true }
              : {}),
          },
          guide_search: {
            enabled: draft.tools.guide_search.enabled,
            ...(toolSecrets["guide_search.bocha_api_key"]?.trim()
              ? { bocha_api_key: toolSecrets["guide_search.bocha_api_key"].trim() }
              : {}),
            ...(toolClearSecrets["guide_search.bocha_api_key"]
              ? { clear_bocha_api_key: true }
              : {}),
            ...(toolSecrets["guide_search.tavily_api_key"]?.trim()
              ? { tavily_api_key: toolSecrets["guide_search.tavily_api_key"].trim() }
              : {}),
            ...(toolClearSecrets["guide_search.tavily_api_key"]
              ? { clear_tavily_api_key: true }
              : {}),
          },
          flyai: {
            enabled: draft.tools.flyai.enabled,
            ...(toolSecrets["flyai.api_key"]?.trim()
              ? { api_key: toolSecrets["flyai.api_key"].trim() }
              : {}),
            ...(toolClearSecrets["flyai.api_key"] ? { clear_api_key: true } : {}),
          },
          rollinggo: {
            enabled: draft.tools.rollinggo.enabled,
            url: draft.tools.rollinggo.url,
            ...(toolSecrets["rollinggo.api_key"]?.trim()
              ? { api_key: toolSecrets["rollinggo.api_key"].trim() }
              : {}),
            ...(toolClearSecrets["rollinggo.api_key"]
              ? { clear_api_key: true }
              : {}),
          },
          amadeus: {
            enabled: draft.tools.amadeus.enabled,
            environment: draft.tools.amadeus.environment,
            ...(toolSecrets["amadeus.api_key"]?.trim()
              ? { api_key: toolSecrets["amadeus.api_key"].trim() }
              : {}),
            ...(toolClearSecrets["amadeus.api_key"]
              ? { clear_api_key: true }
              : {}),
            ...(toolSecrets["amadeus.api_secret"]?.trim()
              ? { api_secret: toolSecrets["amadeus.api_secret"].trim() }
              : {}),
            ...(toolClearSecrets["amadeus.api_secret"]
              ? { clear_api_secret: true }
              : {}),
          },
          open_meteo: {
            enabled: draft.tools.open_meteo.enabled,
            api_url: draft.tools.open_meteo.api_url,
          },
          rail: { enabled: draft.tools.rail.enabled },
          osm: { enabled: draft.tools.osm.enabled },
          rednote: {
            enabled: draft.tools.rednote.enabled,
            cdp_endpoint: draft.tools.rednote.cdp_endpoint,
          },
          diandian: {
            enabled: draft.tools.diandian.enabled,
            profile: draft.tools.diandian.profile,
          },
        },
      };

      const prevSnapshot = snapshot;
      const prevLlmClearKeys = llmClearKeys;
      const prevToolClearSecrets = toolClearSecrets;
      const saved = await api.saveRuntimeSettings(payload);
      const clearedByOriginChange: string[] = [];
      if (prevSnapshot) {
        for (const prevProf of prevSnapshot.llm.profiles) {
          const nextProf = saved.settings.llm.profiles.find((p) => p.id === prevProf.id);
          if (
            nextProf &&
            prevProf.api_key_configured &&
            !nextProf.api_key_configured &&
            !prevLlmClearKeys[prevProf.id] &&
            prevProf.provider === "openai_compat" &&
            nextProf.provider === "openai_compat"
          ) {
            clearedByOriginChange.push(prevProf.label || prevProf.id);
          }
        }
        if (
          prevSnapshot.tools.rollinggo.api_key_configured &&
          !saved.settings.tools.rollinggo.api_key_configured &&
          !prevToolClearSecrets["rollinggo.api_key"]
        ) {
          clearedByOriginChange.push("RollingGo");
        }
      }
      const previousDefault = prevSnapshot?.llm.default_profile ?? "";
      const defaultChanged = Boolean(
        saved.default_profile && saved.default_profile !== previousDefault,
      );
      if (mountedRef.current) {
        setSnapshot(saved.settings);
        resetBuffers(saved.settings);
      }
      onSaved({
        defaultProfile: saved.default_profile,
        defaultChanged,
        models: saved.models,
      });
      pushToast({
        title: saved.tools_activation === "deferred" ? "配置已保存，工具设置等待生效" : "配置已保存并立即生效",
        description:
          clearedByOriginChange.length > 0
            ? `因 URL 域名变更，已自动清除 ${clearedByOriginChange.join("、")} 的旧 API Key，请补充新 Key。`
            : saved.tools_activation === "deferred"
              ? "正在运行的任务结束后，后续查询将使用新工具设置。"
              : "模型选择与外部工具列表已更新",
        tone: "success",
      });
    } catch (error) {
      if (mountedRef.current) {
        setHasVersionConflict(error instanceof ApiError && error.status === 409);
        setSaveError(
          error instanceof ApiError
            ? error.message
            : "配置保存失败，请核对 URL 与必填字段后重试。",
        );
      }
    } finally {
      if (mountedRef.current) {
        setSaving(false);
      }
    }
  };

  const hasConfiguredModel = draft.llm.profiles.some(
    (profile) => profile.enabled && profile.configured,
  );
  const defaultExpandSections = draft.desktop_mode || !hasConfiguredModel;
  const enabledModelsCount = draft.llm.profiles.filter((p) => p.enabled).length;
  const enabledToolsCount = Object.values(draft.tools).filter((t) => t.enabled).length;

  return (
    <section className="runtime-config-panel" aria-label="模型与外部工具自行配置">
      <fieldset className="runtime-fieldset" disabled={saving || loading}>
      <ExpandableCard
        title="大模型与接口配置"
        subtitle="自行启用所需模型，填写 Base URL、模型名与 API Key（保存于本机，不上传代码仓）"
        badge={<span>已启用 {enabledModelsCount} 项</span>}
        defaultExpanded={defaultExpandSections}
      >
        <div className="runtime-card-list">
          {draft.llm.profiles.map((profile) => {
            const testState = testStates[profile.id];
            const isDefault = draft.llm.default_profile === profile.id;
            const isLastEnabled = profile.enabled && enabledModelsCount <= 1;
            return (
              <div
                key={profile.id}
                className={`runtime-model-card${profile.enabled ? "" : " is-disabled"}`}
              >
                <div className="runtime-model-head">
                  <label className="runtime-toggle">
                    <input
                      type="checkbox"
                      checked={profile.enabled}
                      disabled={isLastEnabled}
                      title={isLastEnabled ? "至少保留一个已启用的模型" : undefined}
                      onChange={(event) => {
                        if (!event.target.checked && isLastEnabled) return;
                        updateProfile(profile.id, { enabled: event.target.checked });
                      }}
                    />
                    <strong>{profile.label || profile.id}</strong>
                  </label>
                  <div className="runtime-model-badges">
                    <span className="runtime-tag">
                      {profile.provider === "ollama" ? "本地 Ollama" : "OpenAI 兼容"}
                    </span>
                    <button
                      type="button"
                      className={`runtime-default-btn${isDefault ? " is-active" : ""}`}
                      disabled={!profile.enabled}
                      onClick={() =>
                        setDraft((prev) =>
                          prev
                            ? {
                                ...prev,
                                llm: { ...prev.llm, default_profile: profile.id },
                              }
                            : prev,
                        )
                      }
                    >
                      {isDefault ? "默认模型" : "设为默认"}
                    </button>
                    {!profile.builtin && (
                      <button
                        type="button"
                        className="runtime-icon-btn is-danger"
                        aria-label={`删除自定义模型 ${profile.label}`}
                        onClick={() => removeCustomProfile(profile.id)}
                      >
                        <Trash2 size={14} />
                      </button>
                    )}
                  </div>
                </div>

                <div className="runtime-field-grid">
                  <div className="runtime-field">
                    <label htmlFor={`llm-label-${profile.id}`}>显示名称</label>
                    <input
                      id={`llm-label-${profile.id}`}
                      type="text"
                      value={profile.label}
                      onChange={(event) =>
                        updateProfile(profile.id, { label: event.target.value })
                      }
                    />
                  </div>
                  <div className="runtime-field">
                    <label htmlFor={`llm-provider-${profile.id}`}>协议类型</label>
                    <select
                      id={`llm-provider-${profile.id}`}
                      value={profile.provider}
                      disabled={profile.builtin}
                      onChange={(event) =>
                        updateProfile(profile.id, {
                          provider: event.target.value as "openai_compat" | "ollama",
                        })
                      }
                    >
                      <option value="openai_compat">OpenAI 兼容接口</option>
                      <option value="ollama">本地 Ollama</option>
                    </select>
                  </div>
                  <div className="runtime-field">
                    <label htmlFor={`llm-model-${profile.id}`}>模型名称（Model）</label>
                    <input
                      id={`llm-model-${profile.id}`}
                      type="text"
                      value={profile.model}
                      placeholder={
                        profile.provider === "ollama"
                          ? "如 qwen3.5:4b-64k"
                          : "如 deepseek-chat / gpt-4.1"
                      }
                      onChange={(event) =>
                        updateProfile(profile.id, { model: event.target.value })
                      }
                    />
                  </div>
                  <div className="runtime-field">
                    <label htmlFor={`llm-url-${profile.id}`}>API 地址（Base URL）</label>
                    <input
                      id={`llm-url-${profile.id}`}
                      type="url"
                      value={profile.base_url}
                      placeholder={
                        profile.provider === "ollama"
                          ? "http://127.0.0.1:11434"
                          : "https://api.deepseek.com/v1"
                      }
                      onChange={(event) =>
                        updateProfile(profile.id, { base_url: event.target.value })
                      }
                    />
                  </div>
                </div>

                {profile.provider === "openai_compat" && (
                  <SecretInputRow
                    id={`llm-key-${profile.id}`}
                    label="API Key"
                    configured={profile.api_key_configured}
                    value={llmKeyInputs[profile.id] ?? ""}
                    cleared={Boolean(llmClearKeys[profile.id])}
                    visible={Boolean(showLlmKeys[profile.id])}
                    originChanged={hasProfileOriginChanged(profile)}
                    onChange={(next) => {
                      clearProfileTestState(profile.id);
                      setLlmKeyInputs((prev) => ({ ...prev, [profile.id]: next }));
                      if (next.trim()) {
                        setLlmClearKeys((prev) => ({ ...prev, [profile.id]: false }));
                      }
                    }}
                    onToggleVisible={() =>
                      setShowLlmKeys((prev) => ({
                        ...prev,
                        [profile.id]: !prev[profile.id],
                      }))
                    }
                    onClear={() => clearLlmKey(profile)}
                  />
                )}

                <div className="runtime-probe-row">
                  <button
                    type="button"
                    className="runtime-probe-btn"
                    disabled={Boolean(testState?.loading)}
                    onClick={() => void runLlmProbe(profile)}
                  >
                    <Wifi size={14} />
                    {testState?.loading ? "正在测试…" : "测试连通"}
                  </button>
                  {testState?.result && (
                    <span
                      className={`runtime-test-status ${
                        testState.result.ok ? "is-ok" : "is-fail"
                      }`}
                    >
                      {testState.result.message}
                    </span>
                  )}
                  {testState?.error && (
                    <span className="runtime-test-status is-fail">{testState.error}</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        <div className="runtime-llm-footer">
          <button
            type="button"
            className="runtime-add-btn"
            onClick={addCustomProfile}
          >
            <Plus size={15} />
            添加自定义 OpenAI / Ollama 模型
          </button>
          <label className="runtime-checkbox">
            <input
              type="checkbox"
              checked={draft.llm.fallback_enabled}
              onChange={(event) =>
                setDraft((prev) =>
                  prev
                    ? {
                        ...prev,
                        llm: { ...prev.llm, fallback_enabled: event.target.checked },
                      }
                    : prev,
                )
              }
            />
            <span>本地 Ollama 失败时自动回退到已配置的云端模型</span>
          </label>
        </div>
      </ExpandableCard>

      <ExpandableCard
        title="外部工具按需开关与凭据"
        subtitle="按你的需要开启或关闭地图、攻略检索、机票/酒店、天气、铁路与小红书数据源"
        badge={<span>已启用 {enabledToolsCount}/10 项</span>}
        defaultExpanded={defaultExpandSections}
      >
        <div className="runtime-tools-list">
          {/* 1. 高德地图 */}
          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.amap.enabled}
                  onChange={(e) => updateTool("amap", { enabled: e.target.checked })}
                />
                <strong>高德地图（国内 POI / 公交路线 / 交互底图）</strong>
              </label>
              <span className="runtime-tool-kind">需 Key · 关闭后自动回退 OSM 距离计算</span>
            </div>
            {draft.tools.amap.enabled && (
              <div className="runtime-tool-fields">
                <SecretInputRow
                  id="tool-amap-key"
                  label="AMAP_API_KEY（Web 服务 Key）"
                  configured={draft.tools.amap.api_key_configured}
                  value={toolSecrets["amap.api_key"] ?? ""}
                  cleared={Boolean(toolClearSecrets["amap.api_key"])}
                  visible={Boolean(showToolSecrets["amap.api_key"])}
                  onChange={(v) => setSecretBuffer("amap.api_key", v)}
                  onToggleVisible={() => toggleSecretVisible("amap.api_key")}
                  onClear={() => toggleClearSecret("amap.api_key", draft.tools.amap.api_key_configured)}
                />
                <SecretInputRow
                  id="tool-amap-js-key"
                  label="AMAP_JS_API_KEY（浏览器底图 Key，可选）"
                  configured={draft.tools.amap.js_api_key_configured}
                  value={toolSecrets["amap.js_api_key"] ?? ""}
                  cleared={Boolean(toolClearSecrets["amap.js_api_key"])}
                  visible={Boolean(showToolSecrets["amap.js_api_key"])}
                  onChange={(v) => setSecretBuffer("amap.js_api_key", v)}
                  onToggleVisible={() => toggleSecretVisible("amap.js_api_key")}
                  onClear={() => toggleClearSecret("amap.js_api_key", draft.tools.amap.js_api_key_configured)}
                />
                <SecretInputRow
                  id="tool-amap-js-secret"
                  label="AMAP_JS_SECURITY_CODE（JS 安全密钥，可选）"
                  configured={draft.tools.amap.js_security_code_configured}
                  value={toolSecrets["amap.js_security_code"] ?? ""}
                  cleared={Boolean(toolClearSecrets["amap.js_security_code"])}
                  visible={Boolean(showToolSecrets["amap.js_security_code"])}
                  onChange={(v) => setSecretBuffer("amap.js_security_code", v)}
                  onToggleVisible={() => toggleSecretVisible("amap.js_security_code")}
                  onClear={() => toggleClearSecret("amap.js_security_code", draft.tools.amap.js_security_code_configured)}
                />
              </div>
            )}
          </div>

          {/* 2. 公开攻略检索 */}
          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.guide_search.enabled}
                  onChange={(e) => updateTool("guide_search", { enabled: e.target.checked })}
                />
                <strong>公开攻略检索（Wikivoyage 免 Key + 可选 Bocha / Tavily）</strong>
              </label>
              <span className="runtime-tool-kind">免 Key 默认可用 · 可选增强 Key</span>
            </div>
            {draft.tools.guide_search.enabled && (
              <div className="runtime-tool-fields">
                <SecretInputRow
                  id="tool-bocha-key"
                  label="BOCHA_API_KEY（中文网页搜索，可选）"
                  configured={draft.tools.guide_search.bocha_api_key_configured}
                  value={toolSecrets["guide_search.bocha_api_key"] ?? ""}
                  cleared={Boolean(toolClearSecrets["guide_search.bocha_api_key"])}
                  visible={Boolean(showToolSecrets["guide_search.bocha_api_key"])}
                  onChange={(v) => setSecretBuffer("guide_search.bocha_api_key", v)}
                  onToggleVisible={() => toggleSecretVisible("guide_search.bocha_api_key")}
                  onClear={() => toggleClearSecret("guide_search.bocha_api_key", draft.tools.guide_search.bocha_api_key_configured)}
                />
                <SecretInputRow
                  id="tool-tavily-key"
                  label="TAVILY_API_KEY（全网攻略检索，可选）"
                  configured={draft.tools.guide_search.tavily_api_key_configured}
                  value={toolSecrets["guide_search.tavily_api_key"] ?? ""}
                  cleared={Boolean(toolClearSecrets["guide_search.tavily_api_key"])}
                  visible={Boolean(showToolSecrets["guide_search.tavily_api_key"])}
                  onChange={(v) => setSecretBuffer("guide_search.tavily_api_key", v)}
                  onToggleVisible={() => toggleSecretVisible("guide_search.tavily_api_key")}
                  onClear={() => toggleClearSecret("guide_search.tavily_api_key", draft.tools.guide_search.tavily_api_key_configured)}
                />
              </div>
            )}
          </div>

          {/* 3. 飞猪 FlyAI */}
          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.flyai.enabled}
                  onChange={(e) => updateTool("flyai", { enabled: e.target.checked })}
                />
                <strong>飞猪旅行 FlyAI（国内机票 / 酒店 / 景区）</strong>
              </label>
              <span className="runtime-tool-kind">可选 · 需 Node 与 FLYAI_API_KEY</span>
            </div>
            {draft.tools.flyai.enabled && (
              <div className="runtime-tool-fields">
                <SecretInputRow
                  id="tool-flyai-key"
                  label="FLYAI_API_KEY"
                  configured={draft.tools.flyai.api_key_configured}
                  value={toolSecrets["flyai.api_key"] ?? ""}
                  cleared={Boolean(toolClearSecrets["flyai.api_key"])}
                  visible={Boolean(showToolSecrets["flyai.api_key"])}
                  onChange={(v) => setSecretBuffer("flyai.api_key", v)}
                  onToggleVisible={() => toggleSecretVisible("flyai.api_key")}
                  onClear={() => toggleClearSecret("flyai.api_key", draft.tools.flyai.api_key_configured)}
                />
              </div>
            )}
          </div>

          {/* 4. RollingGo 酒店 */}
          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.rollinggo.enabled}
                  onChange={(e) => updateTool("rollinggo", { enabled: e.target.checked })}
                />
                <strong>RollingGo 酒店参考报价（MCP）</strong>
              </label>
              <span className="runtime-tool-kind">可选 · 支持自定义服务 URL 与 Key</span>
            </div>
            {draft.tools.rollinggo.enabled && (
              <div className="runtime-tool-fields">
                <div className="runtime-field">
                  <label htmlFor="tool-rollinggo-url">RollingGo MCP URL</label>
                  <input
                    id="tool-rollinggo-url"
                    type="url"
                    value={draft.tools.rollinggo.url}
                    placeholder="https://mcp.rollinggo.cn/mcp"
                    onChange={(e) => updateTool("rollinggo", { url: e.target.value })}
                  />
                </div>
                <SecretInputRow
                  id="tool-rollinggo-key"
                  label="ROLLINGGO_API_KEY"
                  configured={draft.tools.rollinggo.api_key_configured}
                  value={toolSecrets["rollinggo.api_key"] ?? ""}
                  cleared={Boolean(toolClearSecrets["rollinggo.api_key"])}
                  visible={Boolean(showToolSecrets["rollinggo.api_key"])}
                  originChanged={Boolean(
                    snapshot?.tools.rollinggo.api_key_configured &&
                      (() => {
                        const nextOrigin = urlOrigin(draft.tools.rollinggo.url.trim() || DEFAULT_ROLLINGGO_URL);
                        return (
                          Boolean(nextOrigin) &&
                          nextOrigin !== urlOrigin(snapshot.tools.rollinggo.url.trim() || DEFAULT_ROLLINGGO_URL)
                        );
                      })(),
                  )}
                  onChange={(v) => setSecretBuffer("rollinggo.api_key", v)}
                  onToggleVisible={() => toggleSecretVisible("rollinggo.api_key")}
                  onClear={() => toggleClearSecret("rollinggo.api_key", draft.tools.rollinggo.api_key_configured)}
                />
              </div>
            )}
          </div>

          {/* 5. Amadeus 航班 */}
          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.amadeus.enabled}
                  onChange={(e) => updateTool("amadeus", { enabled: e.target.checked })}
                />
                <strong>Amadeus 航班参考报价</strong>
              </label>
              <span className="runtime-tool-kind">可选 · 仅当不需要实时国际机票时可关闭</span>
            </div>
            {draft.tools.amadeus.enabled && (
              <div className="runtime-tool-fields">
                <div className="runtime-field">
                  <label htmlFor="tool-amadeus-env">Amadeus 环境</label>
                  <select
                    id="tool-amadeus-env"
                    value={draft.tools.amadeus.environment}
                    onChange={(e) =>
                      updateTool("amadeus", {
                        environment: e.target.value as "test" | "production",
                      })
                    }
                  >
                    <option value="test">test（沙盒，不计入正式预算）</option>
                    <option value="production">production（生产报价）</option>
                  </select>
                </div>
                <SecretInputRow
                  id="tool-amadeus-key"
                  label="AMADEUS_API_KEY"
                  configured={draft.tools.amadeus.api_key_configured}
                  value={toolSecrets["amadeus.api_key"] ?? ""}
                  cleared={Boolean(toolClearSecrets["amadeus.api_key"])}
                  visible={Boolean(showToolSecrets["amadeus.api_key"])}
                  onChange={(v) => setSecretBuffer("amadeus.api_key", v)}
                  onToggleVisible={() => toggleSecretVisible("amadeus.api_key")}
                  onClear={() => toggleClearSecret("amadeus.api_key", draft.tools.amadeus.api_key_configured)}
                />
                <SecretInputRow
                  id="tool-amadeus-secret"
                  label="AMADEUS_API_SECRET"
                  configured={draft.tools.amadeus.api_secret_configured}
                  value={toolSecrets["amadeus.api_secret"] ?? ""}
                  cleared={Boolean(toolClearSecrets["amadeus.api_secret"])}
                  visible={Boolean(showToolSecrets["amadeus.api_secret"])}
                  onChange={(v) => setSecretBuffer("amadeus.api_secret", v)}
                  onToggleVisible={() => toggleSecretVisible("amadeus.api_secret")}
                  onClear={() => toggleClearSecret("amadeus.api_secret", draft.tools.amadeus.api_secret_configured)}
                />
              </div>
            )}
          </div>

          {/* 6. 免 Key 外部数据源开关 */}
          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.open_meteo.enabled}
                  onChange={(e) => updateTool("open_meteo", { enabled: e.target.checked })}
                />
                <strong>Open-Meteo 天气预报</strong>
              </label>
              <span className="runtime-tool-kind">免 Key · 支持可选自建代理 URL</span>
            </div>
            {draft.tools.open_meteo.enabled && (
              <div className="runtime-tool-fields">
                <div className="runtime-field">
                  <label htmlFor="tool-openmeteo-url">自定义 Open-Meteo URL（留空使用官方免费接口）</label>
                  <input
                    id="tool-openmeteo-url"
                    type="url"
                    value={draft.tools.open_meteo.api_url}
                    placeholder="https://api.open-meteo.com"
                    onChange={(e) => updateTool("open_meteo", { api_url: e.target.value })}
                  />
                </div>
              </div>
            )}
          </div>

          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.rail.enabled}
                  onChange={(e) => updateTool("rail", { enabled: e.target.checked })}
                />
                <strong>12306 铁路车次与票价（MCP）</strong>
              </label>
              <span className="runtime-tool-kind">免 Key · 仅依赖本地或内置 Node</span>
            </div>
          </div>

          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.osm.enabled}
                  onChange={(e) => updateTool("osm", { enabled: e.target.checked })}
                />
                <strong>OpenStreetMap 距离与地图链接（MCP）</strong>
              </label>
              <span className="runtime-tool-kind">免 Key</span>
            </div>
          </div>

          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.rednote.enabled}
                  onChange={(e) => updateTool("rednote", { enabled: e.target.checked })}
                />
                <strong>小红书经验笔记（RedNote MCP）</strong>
              </label>
              <span className="runtime-tool-kind">可选 · 可配置共享浏览器 CDP 地址</span>
            </div>
            {draft.tools.rednote.enabled && (
              <div className="runtime-tool-fields">
                <div className="runtime-field">
                  <label htmlFor="tool-rednote-cdp">REDNOTE_CDP_ENDPOINT（可选）</label>
                  <input
                    id="tool-rednote-cdp"
                    type="url"
                    value={draft.tools.rednote.cdp_endpoint}
                    placeholder="http://127.0.0.1:9223"
                    onChange={(e) => updateTool("rednote", { cdp_endpoint: e.target.value })}
                  />
                </div>
              </div>
            )}
          </div>

          <div className="runtime-tool-row">
            <div className="runtime-tool-head">
              <label className="runtime-toggle">
                <input
                  type="checkbox"
                  checked={draft.tools.diandian.enabled}
                  onChange={(e) => updateTool("diandian", { enabled: e.target.checked })}
                />
                <strong>点点问答（需本机安装 @jackwener/opencli）</strong>
              </label>
              <span className="runtime-tool-kind">可选</span>
            </div>
            {draft.tools.diandian.enabled && (
              <div className="runtime-tool-fields">
                <div className="runtime-field">
                  <label htmlFor="tool-diandian-profile">DIANDIAN_OPENCLI_PROFILE（可选）</label>
                  <input
                    id="tool-diandian-profile"
                    type="text"
                    value={draft.tools.diandian.profile}
                    placeholder="留空则使用共享浏览器"
                    onChange={(e) => updateTool("diandian", { profile: e.target.value })}
                  />
                </div>
              </div>
            )}
          </div>
        </div>
      </ExpandableCard>
      </fieldset>

      {loadError && (
        <p className="runtime-save-error" role="alert">
          {loadError}
        </p>
      )}
      {saveError && (
        <p className="runtime-save-error" role="alert">
          {saveError}
        </p>
      )}
      <div className="runtime-actions">
        <button
          type="button"
          className="runtime-save-btn"
          disabled={saving || loading}
          onClick={() => void handleSave()}
        >
          <Save size={15} />
          {saving ? "正在保存…" : "保存配置"}
        </button>
        {hasVersionConflict && (
          <button
            type="button"
            className="runtime-reset-btn"
            disabled={saving || loading}
            onClick={() => void loadSettings()}
          >
            <RotateCcw size={15} />
            重新加载最新配置
          </button>
        )}
        {snapshot && (
          <button
            type="button"
            className="runtime-reset-btn"
            disabled={saving || !isDirty}
            onClick={() => resetBuffers(snapshot)}
          >
            <RotateCcw size={15} />
            重置修改
          </button>
        )}
        {isDirty && (
          <span className="runtime-secret-pill is-warn" role="status">
            有未保存修改
          </span>
        )}
      </div>
    </section>
  );
}
