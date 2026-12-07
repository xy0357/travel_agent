<div align="center">

# 旅程 · Travel Agent

**以多助手群聊协作为核心的中文旅行规划工作台：把口语化出行想法转化为结构化、可毫秒级局部微调、可追溯原始证据的多天行程。**

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)
![Node.js](https://img.shields.io/badge/Node.js-24%2B-339933.svg)
![Platform](https://img.shields.io/badge/Platform-Windows%20Desktop%20%7C%20Web%20%7C%20Docker-475569.svg)

[核心亮点](#核心亮点) · [桌面版下载](#方式一windows-绿色桌面版推荐--解压即用) · [源码与 Docker](#方式二源码运行windows--macos--linux) · [模型配置](#模型与数据源配置) · [系统架构](#系统架构与目录结构) · [发布打包](#构建与发布桌面安装包) · [开发与测试](#开发测试与运维)

</div>

---

## 核心亮点

### 1. 多专职助手群聊协作工作台
- **9 位助手协同分工**：`规划师`、`12306`、`高德地图`、`攻略搜索`、`飞猪旅行`、`气象`、`小红书`、`点点`、`校验器` 在同一协作视图中实时联动，群聊卡片、流式思考与右侧「当前行程 / 谁在工作 / 候选池」同步更新（支持 `Ctrl+K` 命令面板、`Alt+N` 新建旅程）。
- **`@工具` 定向直呼与采纳**：输入 `@12306`、`@飞猪`、`@高德`、`@攻略`、`@小红书`、`@点点`、`@气象` 时直接返回独立查询卡片，不覆写主行程；支持「改用此项 / 批量采纳 / 加入候选池」。
- **运行中实时插话（Live Steering）**：规划进行中可随时通过输入框或 `POST /api/runs/{run_id}/steer` 补充新约束（如临时改车站、调整节奏），平滑引导当前轮次收敛。

### 2. 毫秒级 0-LLM 局部快改与行中动态应急重排
- **确定性局部快改（实测约 `5.87 ms`）**：支持车次时间平移、景点餐饮增删替换与跨日去重、时间轴行内微调（`+30 分 / -30 分 / 移除`）、单日坐标顺路重排、跨日互换、雨天「室内 Plan B」及已订票务/住宿锁定。
- **候选池拖拽排程与一键撤销**：群聊推荐卡片可收藏至右侧候选池并直接拖拽排入指定日期，也支持日程项同日/跨日拖拽；每次局部改写生成 `itinerary_diff` 快照并支持一键「撤销此改」。
- **行中「从现在开始」应急重排**：遇到晚点或堵车时，冻结已完成日程并守住晚间住宿与返程硬截止，自动顺延后续弹性项目。

### 3. 客观事实与社区攻略分区溯源
- **核心证据先行 + 后台攻略软融合**：铁路、地图路线与天气就绪后主行程立即交付，`点点` / `小红书` 在独立超时保护下后台并行提炼避坑与顺路亮点，支持单源失败一键重试与「并入行程」。
- **双向证据反查**：预算分项与交通接驳行可反向定位到群聊中的原始工具卡片；开放式经验攻略与官方客观事实（班次、天气、路线、预约规则）严格分区展示。
- **顺路距离徽章**：基于高德与行程坐标实时标注推荐卡片「顺路 · 距第 X 天 N km」或「绕路提示」。

### 4. 全流程出行百宝箱与微信群分享长图
- **智能粘贴识别**：自动识别 12306 短信、航班/酒店确认单、订单截图（多模态视觉提取）及小红书分享文案，一键锁定已订信息或导入种草点位。
- **多人偏好调和**：拆解同行成员在作息、体力、饮食上的分歧，生成「主线同行 + 分头自由活动 + 汇合用餐」协调方案。
- **深度行程助手**：法定节假日与热门景区抢票放票时间提醒（支持导出抢票日历 `.ics`）、高铁/航班/自驾门到门耗时对比、景点周边酒店推荐、出境汇率换算、智能行前清单与精确到「分」的多人 AA 结算。
- **微信群分享长图与离线导出**：纯前端 Canvas 2D 渲染 750px 竖版高清长图（全程总览 / 单日卡片），支持一键复制粘贴到微信群或导出 `.png`、独立离线 `.html` 路书、`.ics` 日历、Markdown 与打印/PDF。

### 5. 本地优先与隐私安全边界
- **零成本本机运行**：默认支持本地 Ollama（`qwen3.5:4b-64k`），也可接入 DeepSeek、智谱 GLM、OpenAI 或任意 OpenAI 兼容端点；本地模型失败可配置单次云端回退。
- **数据不出本机 & 边界明确**：对话记录、运行状态与凭据默认保存在本地且不被仓库跟踪；向外部云模型发送文本前自动脱敏常见凭据与个人敏感字段；**不执行**自动购票、预订或支付操作，不保证实时余票。

---

## 快速开始

### 方式一：Windows 绿色桌面版（推荐 · 解压即用）

适合普通用户直接下载放到 **桌面** 使用，**无需提前安装 Python 或 Node.js**：

1. 前往本仓库右侧 **Releases** 页面，下载最新发布的便携压缩包 `TravelAgent-win64-portable.zip`（如需校验完整性可一并下载 `SHA256SUMS.txt`）。
2. 将压缩包解压到 **桌面**（或任意纯英文/中文路径，如 `D:\TravelAgent`），得到 `TravelAgent` 文件夹。
3. 进入文件夹，双击 **`TravelAgent.exe`** 即可启动桌面应用窗口。

> **便携目录与首次配置说明**
> - 压缩包已内置便携版 `node.exe`、`.mcp/{rail,osm,flyai}` 工具依赖与 `.portable` 标记文件，全部配置（`data/user_settings.json`）与历史记录都会保存在当前文件夹的 `data/` 与 `runs/` 下；删除文件夹即可完全卸载。
> - **首次使用模型配置**：打开应用后点击右上角 **规划设置** → 启用本机 **Ollama**，或填写任意云端模型（DeepSeek / GLM / OpenAI / 自定义兼容接口）的 `Base URL` 与 `API Key` → 点击 **测试连通** 并保存即可开始规划。
> - **系统提示处理**：由于未购买商业代码签名证书，Windows SmartScreen 首次打开可能提示“已保护你的电脑”，点击 **更多信息 → 仍要运行** 即可。若本机未安装 Edge WebView2 运行时，可通过命令行执行 `TravelAgent.exe --browser` 以默认浏览器模式打开。

<details>
<summary>使用 SHA256 校验桌面压缩包（可选）</summary>

```powershell
# 在下载目录对比 SHA256SUMS.txt
(Get-FileHash .\TravelAgent-win64-portable.zip -Algorithm SHA256).Hash.ToLower()
Get-Content .\SHA256SUMS.txt
```

</details>

---

### 方式二：源码运行（Windows / macOS / Linux）

前置依赖：**Python 3.12**、**Node.js 24+**（含 `npm` / `npx`），以及本地 Ollama 或任意 1 个云端兼容模型。

```powershell
# 1. 创建虚拟环境并安装锁定后端依赖
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --require-hashes -r requirements.lock
# 或使用 venv + pip：python -m venv .venv && .\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.lock

# 2. 安装前端与核心 MCP 工具依赖（12306、OSM 与 FlyAI）
npm --prefix web ci
npm --prefix .mcp/rail ci
npm --prefix .mcp/osm ci
npm --prefix .mcp/flyai ci

# 3. 初始化本机环境变量（仅保存在本地 .env，禁止提交仓库）
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

# 4. 检查运行时并一键启动
.\.venv\Scripts\python.exe -m scripts.check_runtime
.\.venv\Scripts\python.exe -m agent.cli --list-models
./scripts/start.ps1
```

macOS / Linux 可使用 `./scripts/start.sh`。启动后访问 `http://127.0.0.1:5173`，点击右上角 **规划设置（运行状态）** 可在不触发计费查询的前提下只读检查本机模型与工具就绪状态；源码环境也支持 `.\.venv\Scripts\python.exe -m desktop.launcher --browser` 以桌面模式运行。

---

### 方式三：Docker / Docker Compose

项目提供多阶段 [Dockerfile](Dockerfile)，单容器同时托管后端 API、静态构建前端以及锁定的 `.mcp/{rail,osm,flyai}` 子服务：

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker build -t travel-agent .
docker run -d --name travel-agent --env-file .env -p 127.0.0.1:8000:8000 -v ${PWD}/data:/app/data -v ${PWD}/runs:/app/runs -v ${PWD}/artifacts:/app/artifacts travel-agent
```

私有模式默认在 Web 进程内执行，启动后访问 `http://127.0.0.1:8000`。

<details>
<summary>展开：公网多用户队列部署（Docker Compose + Reverse Proxy）</summary>

1. 在 `.env` 设置 `AGENT_AUTH_MODE=public`、`AGENT_RUN_DB_PATH=data/runs.sqlite3` 以及对外访问域名 `AGENT_ALLOWED_HOSTS`（例如 `travel.example.com`，若经反向代理转发端口可按需包含端口）。
2. 鉴权可选 `AGENT_PUBLIC_AUTH_SECRET`（校验签名令牌），或同时配置 `AGENT_TRUSTED_PROXY_HEADER` 与 `AGENT_TRUSTED_PROXIES`（由受信任反向代理注入身份），并由反向代理对外提供 HTTPS。
3. 启动排队版 Web（`127.0.0.1:8001:8000`）与工作进程（Linux 宿主机需预先创建 `data`、`runs`、`artifacts` 并授权 UID/GID `1000` 写入，例如 `chown -R 1000:1000 data runs artifacts`）：

```powershell
docker compose --profile queue up -d --build
docker compose --profile queue ps
```

</details>

---

## 模型与数据源配置

模型档案定义在 [config/llm_profiles.yaml](config/llm_profiles.yaml)，估算单价表在 [config/models.yaml](config/models.yaml)，完整环境变量模板见 [.env.example](.env.example)。在桌面或私网模式下，**所有模型档案、自定义兼容接口与外部工具开关均可在界面「规划设置」中直接填写、连通性测试并热生效**（保存至本地 `data/user_settings.json`）。当 `AGENT_LLM_FAILURE_FALLBACK_ENABLED=true` 且所选本地 Ollama 推理失败时，会单次切换至 `AGENT_LLM_FALLBACK_PROFILE`（默认 `deepseek-chat`）。

| Profile ID | 显示名称 | 默认模型标识 | 接入环境变量 |
| --- | --- | --- | --- |
| `ollama-qwen3.5-4b`（默认） | Qwen3.5 4B · 本地 64K | `qwen3.5:4b-64k` | `OLLAMA_BASE_URL`（无需 Key） |
| `deepseek-chat` | DeepSeek Chat | `deepseek-chat` | `DEEPSEEK_BASE_URL`、`DEEPSEEK_API_KEY` |
| `glm-4.7-flash` | GLM-4.7-Flash | `glm-4.7-flash` | `GLM_BASE_URL`、`GLM_API_KEY` |
| `openai-gpt` | OpenAI GPT-4o | `gpt-4o` | `OPENAI_BASE_URL`、`OPENAI_API_KEY` |

<details>
<summary>展开：可选增强数据源说明（高德地图 / 飞猪 FlyAI / 攻略检索 / 小红书 / 点点）</summary>

无需任何付费第三方 Key 即可体验完整规划、Open-Meteo 天气、12306 铁路查询与 `.ics` / Markdown / 长图导出；按需填写以下环境变量或界面开关即可启用增强能力：

| 能力 | 环境变量 / 初始化 | 说明 |
| --- | --- | --- |
| 高德地点与道路路线 | `AMAP_API_KEY` | 校验城市内真实路线耗时及关键词景点/美食 POI 候选 |
| 公开攻略搜索（默认可用） | `GUIDE_SEARCH_ENABLED`（可选 `BOCHA_API_KEY` / `TAVILY_API_KEY`） | 留空 Key 时默认使用零配置 Wikivoyage/Wikipedia；内置单次调用上限与 48h 缓存 |
| 飞猪旅行 FlyAI（国内机票/酒店） | `FLYAI_API_KEY`（`.mcp/flyai` 内置 CLI） | 查询国内实时航班与景点周边酒店参考价；内置 100 次/日限额保护 |
| 浏览器真实地图 | `AMAP_JS_API_KEY`、`AMAP_JS_SECURITY_CODE` | 与 Web 服务 Key 分开；建议在高德控制台限制访问域名 |
| 小红书攻略（可选） | `./scripts/start_rednote_browser.ps1` + `REDNOTE_CDP_ENDPOINT` | 在专用 Edge 窗口由用户亲自登录，默认 CDP 端口 `127.0.0.1:9223` |
| 点点问答（可选） | 安装 `@jackwener/opencli`、开启 `DIANDIAN_ENABLED` | AI 攻略仅作灵感与避坑提示；认证状态见 `python -m scripts.diagnostics.check_diandian` |
| 酒店 / 航班参考报价（可选） | `ROLLINGGO_API_KEY` / `AMADEUS_API_KEY`、`AMADEUS_API_SECRET` | 仅查询参考报价，不发起真实下单；sandbox/test 价格不计入真实预算 |

</details>

---

## 系统架构与目录结构

```mermaid
flowchart TD
  U["用户输入 / @工具直呼 / 智能粘贴 / 拖拽 / 群偏好调和"] --> R{"群聊路由与意图解析"}
  R -->|"@工具 直呼"| DT["轻量单工具直连（不改主行程）"]
  R -->|"局部微调 / 拖拽 / 从现在应急重排"| PP["确定性局部 Patch & 应急重排（0 LLM / 快照可撤回）"]
  R -->|"全新规划 / 全局重排 / 运行中插话 steer"| PL["规划师与 EvidenceExecutor 并行检索"]
  PL -->|"核心证据就绪先行交付"| VAL["校验器核验（接驳 / 时间 / 预算溯源）"]
  PL -->|"独立超时保护异步运行"| BG["后台攻略软融合（点点 / 小红书 + 顺路徽章）"]
  DT --> TL["会话时间线持久化 & SSE 投影"]
  PP --> VAL
  VAL --> TL
  BG -->|"guide_highlights"| TL
  TL --> UI["群聊卡片 <-> 实时行程 / 候选池 / 地图 <-> 微信长图 & 多格式导出"]
```

| 目录 | 职责 |
| --- | --- |
| `agent/planning/`、`runtime/`、`llm/` | 意图与多轮追问解析、多人偏好调和、分阶段运行循环、模型路由与脱敏网关 |
| `agent/integrations/`、`maps/`、`itinerary/` | MCP 网关与并发证据执行、高德/OSM 地图、局部 Patch 与应急重排 |
| `agent/web/`、`storage/`、`memory/` | Starlette API 与 SSE 投影、运行设置接口、智能粘贴解析、SQLite 状态与长期记忆 |
| `web/` | React + TypeScript 协作工作台、实时 Dock、候选池拖拽、微信长图导出与 Playwright 契约 |
| `desktop/` | Windows 桌面端启动器、单实例互斥、系统托盘与 PyInstaller 打包规格（`travel_agent.spec`） |
| `config/`、`.mcp/` | 模型档案、单价配置、MCP 服务清单与锁定子包依赖 |
| `eval/`、`scripts/`、`tests/` | 离线问答与多轮群聊评测集、构建/诊断/门禁脚本与全量前后端自动化测试 |

---

## 构建与发布桌面安装包

仓库已内置 Windows 绿色便携版自动构建工作流 [.github/workflows/release-desktop.yml](.github/workflows/release-desktop.yml) 与本地打包脚本 [scripts/build_desktop.ps1](scripts/build_desktop.ps1)。

### 方式 A：通过 GitHub Releases 自动构建发布（推荐维护者使用）

推送 `v*` 版本标签后，GitHub Actions 会在 `windows-latest` 环境中自动构建并上传 `TravelAgent-win64-portable.zip` 与 `SHA256SUMS.txt` 至对应 **Release**：

```powershell
git tag v0.1.0
git push origin v0.1.0
```

也可在 GitHub 仓库 **Actions → Release Windows Desktop → Run workflow** 手动触发（填写 `release_tag` 如 `v0.1.0` 会直接发布 Release，留空则仅作为 Workflow Artifact 下载测试）。

### 方式 B：在本地 Windows 电脑手动打包 `.exe` 便携包

前置要求：**Python 3.12**、**Node.js 24+**（会在项目内创建 `.venv-desktop` 专用构建环境，无需手动安装 PyInstaller）：

```powershell
# 基础桌面版（产物位于 dist/TravelAgent/TravelAgent.exe，默认数据在 %LOCALAPPDATA%\TravelAgent）
./scripts/build_desktop.ps1

# 内置便携 node.exe 与 .mcp/{rail,osm,flyai}，并生成可直接分发的桌面绿色压缩包 dist/TravelAgent-win64-portable.zip
./scripts/build_desktop.ps1 -BundleNode -Portable
```

---

## 开发、测试与运维

<details>
<summary>展开：三层质量门禁、分项测试、热备与清理命令</summary>

```powershell
# 一键三层回归门禁（群聊评测 + 全量非 live pytest + 前端单测/构建 + Edge Playwright）
.\.venv\Scripts\python.exe scripts/evaluation/regression_gate.py
# 附带真实高德地图 Playwright 契约 / 真机多轮冒烟：
.\.venv\Scripts\python.exe scripts/evaluation/regression_gate.py --live-amap
.\.venv\Scripts\python.exe scripts/evaluation/regression_gate.py --live-smoke
# 真机冒烟脚本离线自检 / 模型实时探针：
node scripts/evaluation/live_group_chat_smoke.mjs --self-check
.\.venv\Scripts\python.exe scripts/evaluation/benchmark_models.py --timeout 45 --markdown

# 分项测试与静态检查
.\.venv\Scripts\python.exe scripts/evaluation/evaluate_group_chat.py --gate
.\.venv\Scripts\python.exe -m pytest -q -m "not live" -p no:cacheprovider --basetemp pytest-tmp/local
.\.venv\Scripts\python.exe -m ruff check agent scripts tests desktop
.\.venv\Scripts\python.exe -m scripts.maintenance.check_public_tree --history
.\.venv\Scripts\python.exe -m scripts.maintenance.check_refactor_consistency
.\.venv\Scripts\python.exe -m agent.evaluation.runner --output artifacts/eval/report.json
npm --prefix web test
npm --prefix web run build
npm --prefix web run test:browser

# 日常运维（执行清理或恢复前请先停止后台与测试进程）
.\.venv\Scripts\python.exe -m scripts.check_runtime
.\.venv\Scripts\python.exe -m scripts.maintenance.backup_runs backup-project --project-root . --output-dir backups/backup-latest
.\.venv\Scripts\python.exe -m scripts.maintenance.backup_runs verify-project --backup-dir backups/backup-latest
.\.venv\Scripts\python.exe -m scripts.maintenance.purge_memory
./scripts/clean_project.ps1
./scripts/clean_project.ps1 -Apply -Extended
```

</details>

---

## 隐私边界与开源协议

- **隐私与凭证隔离**：`.env`、`data/`、`runs/`、`artifacts/`、`backups/`、`output/` 均保存在本地且被 `.gitignore` 忽略；向外部分模型发送正文前自动清理凭据，非字面回环地址同时脱敏常见邮箱、手机号和身份证形态字段；历史「隐藏」可撤销，物理清除需按会话手动核对副本。CI 使用 `python -m scripts.maintenance.check_public_tree --history` 持续扫描工作树与全部 Git 历史对象。
- **开源协议**：本项目源码以 [MIT License](LICENSE) 开源；基础行政区划数据许可见 [china-regions.LICENSE.txt](web/src/data/china-regions.LICENSE.txt)。
