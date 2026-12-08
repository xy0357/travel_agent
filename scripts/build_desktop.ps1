param(
  [switch]$BundleNode,
  [switch]$BundleNpm,
  [switch]$Portable,
  [switch]$SkipFrontendBuild
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root

if (-not $SkipFrontendBuild) {
  $npm = Get-Command "npm.cmd" -ErrorAction SilentlyContinue
  if (-not $npm) { $npm = Get-Command "npm" -ErrorAction SilentlyContinue }
  if (-not $npm) { throw "未找到 npm，无法构建 web/dist 前端静态资源。" }
  & $npm.Source --prefix (Join-Path $root "web") run build
  if ($LASTEXITCODE -ne 0) { throw "前端构建失败。" }
}

if (-not (Test-Path (Join-Path $root "web/dist/index.html"))) {
  throw "缺少 web/dist/index.html；请先运行 npm --prefix web run build。"
}

$desktopVenv = Join-Path $root ".venv-desktop"
$venvPython = Join-Path $desktopVenv "Scripts/python.exe"
if (-not (Test-Path $venvPython)) {
  $basePython = Join-Path $root ".venv/Scripts/python.exe"
  if (-not (Test-Path $basePython)) {
    $cmd = Get-Command "python" -ErrorAction Stop
    $basePython = $cmd.Source
  }
  Write-Host "创建桌面打包专用虚拟环境：.venv-desktop"
  & $basePython -m venv $desktopVenv
  if ($LASTEXITCODE -ne 0) { throw "创建 .venv-desktop 失败。" }
}

& $venvPython -m pip install --require-hashes -r (Join-Path $root "requirements.lock")
if ($LASTEXITCODE -ne 0) { throw "安装 requirements.lock 失败。" }
$desktopConstraints = Join-Path $desktopVenv "requirements-constraints.txt"
$stripHashes = @'
from pathlib import Path
import sys

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
lines = []
for raw in src.read_text(encoding="utf-8").splitlines():
    stripped = raw.strip()
    if not stripped or stripped.startswith("#") or stripped.startswith("--hash="):
        continue
    lines.append(stripped.rstrip("\\").strip())
dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
'@
try {
  $stripHashes | & $venvPython - (Join-Path $root "requirements.lock") $desktopConstraints
  if ($LASTEXITCODE -ne 0) { throw "生成桌面依赖版本约束文件失败。" }
  & $venvPython -m pip install -c $desktopConstraints -r (Join-Path $root "requirements-desktop.txt")
  if ($LASTEXITCODE -ne 0) { throw "安装 requirements-desktop.txt 失败。" }
} finally {
  Remove-Item -LiteralPath $desktopConstraints -Force -ErrorAction SilentlyContinue
}

& $venvPython -m PyInstaller --noconfirm --clean (Join-Path $root "desktop/travel_agent.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller 打包失败。" }

$bundleDir = Join-Path $root "dist/TravelAgent"
$internalDir = Join-Path $bundleDir "_internal"

$exeConfigSrc = Join-Path $root "desktop/TravelAgent.exe.config"
if (-not (Test-Path -LiteralPath $exeConfigSrc)) {
  throw "缺少 desktop/TravelAgent.exe.config；无法启用受下载标记程序集加载配置。"
}
$exeConfigDst = Join-Path $bundleDir "TravelAgent.exe.config"
Copy-Item -LiteralPath $exeConfigSrc -Destination $exeConfigDst -Force
if (-not (Test-Path -LiteralPath $exeConfigDst)) {
  throw "复制 TravelAgent.exe.config 失败：$exeConfigDst"
}

$mcpEntrypoints = @{
  rail  = "node_modules/12306-mcp/build/index.js"
  osm   = "node_modules/osm-mcp-server/index.js"
  flyai = "node_modules/@fly-ai/flyai-cli/dist/flyai-bundle.cjs"
}
$npm = Get-Command "npm.cmd" -ErrorAction SilentlyContinue
if (-not $npm) { $npm = Get-Command "npm" -ErrorAction SilentlyContinue }
if (-not $npm) { throw "未找到 npm，无法按锁文件安装桌面 MCP 依赖。" }
$verifyLockedDependencies = @'
import json
import sys
from pathlib import Path

package_dir = Path(sys.argv[1])
manifest = json.loads((package_dir / "package.json").read_text(encoding="utf-8"))
lock = json.loads((package_dir / "package-lock.json").read_text(encoding="utf-8"))
for name in manifest["dependencies"]:
    module = f"node_modules/{name}"
    expected = lock["packages"][module]["version"]
    installed = json.loads((package_dir / module / "package.json").read_text(encoding="utf-8"))
    if installed["version"] != expected:
        raise SystemExit(f"{name}: installed {installed['version']}, lock requires {expected}")
'@
foreach ($mcpName in @("rail", "osm", "flyai")) {
  $srcPkg = Join-Path $root ".mcp/$mcpName"
  $dstPkg = Join-Path $internalDir ".mcp/$mcpName"
  New-Item -ItemType Directory -Force -Path $dstPkg | Out-Null
  $lockFile = Join-Path $srcPkg "package-lock.json"
  Copy-Item -LiteralPath (Join-Path $srcPkg "package.json") -Destination $dstPkg -Force
  Copy-Item -LiteralPath $lockFile -Destination $dstPkg -Force
  $dstModules = Join-Path $dstPkg "node_modules"
  & $npm.Source --prefix $dstPkg ci --omit=dev
  if ($LASTEXITCODE -ne 0) { throw "安装 .mcp/$mcpName 依赖失败（npm ci 退出码 $LASTEXITCODE）。" }
  $verifyLockedDependencies | & $venvPython - $dstPkg
  if ($LASTEXITCODE -ne 0) { throw "打包 .mcp/$mcpName 失败：依赖版本校验失败。" }
  $entrypoint = Join-Path $dstPkg $mcpEntrypoints[$mcpName]
  if ((-not (Test-Path -LiteralPath $dstModules)) -or (-not (Test-Path -LiteralPath $entrypoint))) {
    throw "打包 .mcp/$mcpName 失败：缺少 node_modules 或入口文件 $($mcpEntrypoints[$mcpName])。"
  }
}

$nodeForBundle = Get-Command "node" -ErrorAction SilentlyContinue
if (-not $nodeForBundle) { throw "未找到 node，无法压缩裁剪桌面 MCP 依赖。" }
$rolldownPath = Join-Path $root "web/node_modules/rolldown/dist/index.mjs"
if (-not (Test-Path -LiteralPath $rolldownPath)) {
  throw "缺少 web/node_modules/rolldown；请先运行 npm --prefix web ci。"
}
& $nodeForBundle.Source (Join-Path $root "scripts/bundle_desktop_mcp.mjs") $internalDir
if ($LASTEXITCODE -ne 0) { throw "桌面 MCP 单文件打包失败（退出码 $LASTEXITCODE）。" }

if ($BundleNode) {
  $nodeCmd = Get-Command "node" -ErrorAction SilentlyContinue
  if (-not $nodeCmd) { throw "指定了 -BundleNode，但未在本机 PATH 找到 node.exe。" }
  $realNodeExe = $null
  $prevEap = $ErrorActionPreference
  try {
    $ErrorActionPreference = "Continue"
    $rawNodeOut = & $nodeCmd.Source -p "process.execPath" 2>$null
    $lastLine = @($rawNodeOut | Where-Object { $null -ne $_ -and $_.ToString().Trim().Length -gt 0 }) | Select-Object -Last 1
    if ($null -ne $lastLine) {
      $candidateNode = [string]$lastLine
      $candidateNode = $candidateNode.Trim()
      if ($candidateNode -and (Test-Path -LiteralPath $candidateNode)) {
        $realNodeExe = $candidateNode
      }
    }
  } catch {
    $realNodeExe = $null
  } finally {
    $ErrorActionPreference = $prevEap
  }
  if (-not $realNodeExe) {
    $realNodeExe = $nodeCmd.Source
  }
  $nodeOut = Join-Path $bundleDir "runtime/node"
  New-Item -ItemType Directory -Force -Path $nodeOut | Out-Null
  Copy-Item -LiteralPath $realNodeExe -Destination (Join-Path $nodeOut "node.exe") -Force

  # Bundle npm/npx shims only when explicitly requested via -BundleNpm (saves ~11.5 MB by default).
  if ($BundleNpm) {
    $nodeDir = Split-Path -Parent $realNodeExe
    foreach ($shim in @("npm", "npm.cmd", "npm.ps1", "npx", "npx.cmd", "npx.ps1")) {
      $shimPath = Join-Path $nodeDir $shim
      if (Test-Path -LiteralPath $shimPath) {
        Copy-Item -LiteralPath $shimPath -Destination (Join-Path $nodeOut $shim) -Force
      }
    }
    $bundledNpmDir = Join-Path $nodeDir "node_modules/npm"
    if (Test-Path -LiteralPath $bundledNpmDir) {
      $dstNpmDir = Join-Path $nodeOut "node_modules/npm"
      New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dstNpmDir) | Out-Null
      Copy-Item -LiteralPath $bundledNpmDir -Destination $dstNpmDir -Recurse -Force
    }
    if ((Test-Path -LiteralPath (Join-Path $nodeOut "npx.cmd")) -and -not (Test-Path -LiteralPath (Join-Path $nodeOut "node_modules/npm/bin/npx-cli.js"))) {
      throw "指定了 -BundleNpm 并复制了 npx.cmd，但未找到配套 node_modules/npm/bin/npx-cli.js（Node 安装目录：$nodeDir）。"
    }
  }
}

$startupTempRoot = Join-Path ([IO.Path]::GetTempPath()) ("travel-agent-startup-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $startupTempRoot | Out-Null
$hadDataRoot = Test-Path Env:TRAVEL_AGENT_DATA_ROOT
$prevDataRoot = $env:TRAVEL_AGENT_DATA_ROOT
try {
  $env:TRAVEL_AGENT_DATA_ROOT = $startupTempRoot
  $startupProc = Start-Process -FilePath "$bundleDir\TravelAgent.exe" -ArgumentList "--check-startup" -Wait -PassThru
  if ($startupProc.ExitCode -ne 0) {
    $startupLog = Join-Path $startupTempRoot "data/desktop.log"
    if (Test-Path -LiteralPath $startupLog) { Get-Content -LiteralPath $startupLog -Tail 80 }
    throw "桌面启动自检失败（TravelAgent.exe --check-startup 退出码 $($startupProc.ExitCode)）。"
  }
} finally {
  if ($hadDataRoot) {
    $env:TRAVEL_AGENT_DATA_ROOT = $prevDataRoot
  } else {
    Remove-Item Env:TRAVEL_AGENT_DATA_ROOT -ErrorAction SilentlyContinue
  }
  Remove-Item -LiteralPath $startupTempRoot -Recurse -Force -ErrorAction SilentlyContinue
}

if ($Portable) {
  New-Item -ItemType File -Path (Join-Path $bundleDir ".portable") -Force | Out-Null
  $zipPath = Join-Path $root "dist/TravelAgent-win64-portable.zip"
  if (Test-Path $zipPath) { Remove-Item -LiteralPath $zipPath -Force }
  Compress-Archive -Path $bundleDir -DestinationPath $zipPath -CompressionLevel Optimal
  Write-Host "已生成绿色便携包：$zipPath"
}

Write-Host "桌面版构建完成：$bundleDir\TravelAgent.exe"
