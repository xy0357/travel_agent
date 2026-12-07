param(
  [ValidateRange(30, 900)][int]$TimeoutSeconds = 300,
  [string]$EdgeExecutablePath,
  [string]$DataRoot,
  [switch]$CheckOnly,
  [switch]$InteractiveWorker
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$dataRoot = if ($DataRoot -and $DataRoot.Trim()) {
  $DataRoot.Trim()
} elseif ($env:TRAVEL_AGENT_DATA_ROOT -and $env:TRAVEL_AGENT_DATA_ROOT.Trim()) {
  $env:TRAVEL_AGENT_DATA_ROOT.Trim()
} else {
  $root
}
$npm = Get-Command "npm.cmd" -ErrorAction SilentlyContinue
if (-not $npm) { $npm = Get-Command "npm" -ErrorAction SilentlyContinue }
if (-not $npm) { throw "缺少 npm；请先安装 Node.js/npm。" }
$node = Get-Command "node" -ErrorAction SilentlyContinue
if (-not $node) { throw "缺少 node；请先安装 Node.js。" }

$edgeCandidates = @(
  $EdgeExecutablePath,
  $env:PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
  "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
  "C:\Program Files\Microsoft\Edge\Application\msedge.exe"
) | Where-Object { $_ }
$edge = $edgeCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $edge) { throw "未找到 Microsoft Edge；请安装 Edge 或设置 PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH。" }

$cacheRoots = @(
  (Join-Path $dataRoot ".cache/npm-rednote"),
  (Join-Path $root ".cache/npm-rednote")
)
$globalNpmCache = (& $npm.Source config get cache 2>$null | Select-Object -Last 1)
if ($globalNpmCache) {
  $trimmedGlobal = $globalNpmCache.Trim()
  if ($trimmedGlobal) { $cacheRoots += $trimmedGlobal }
}
$packageDir = $null
$npxDirs = foreach ($cacheRoot in ($cacheRoots | Select-Object -Unique)) {
  $npxRoot = Join-Path $cacheRoot "_npx"
  if (Test-Path -LiteralPath $npxRoot) {
    Get-ChildItem -LiteralPath $npxRoot -Directory -ErrorAction SilentlyContinue
  }
}
foreach ($entry in ($npxDirs | Sort-Object LastWriteTime -Descending)) {
  $modules = Join-Path $entry.FullName "node_modules"
  $candidate = Join-Path $modules "rednote-mcp"
  $manifest = Join-Path $candidate "package.json"
  if (-not (Test-Path -LiteralPath $manifest)) { continue }
  try { $version = (Get-Content -LiteralPath $manifest -Raw -Encoding utf8 | ConvertFrom-Json).version }
  catch { continue }
  if (
    $version -eq "0.2.3" -and
    (Test-Path -LiteralPath (Join-Path $modules "playwright")) -and
    (Test-Path -LiteralPath (Join-Path $candidate "dist/auth/cookieManager.js"))
  ) {
    $packageDir = $candidate
    break
  }
}
if (-not $packageDir) {
  throw "npm 缓存中未找到 rednote-mcp@0.2.3。先启动旅程并执行一次小红书搜索，再运行此脚本。"
}

$nodeModules = Split-Path -Parent $packageDir
$runner = Join-Path $PSScriptRoot "rednote/rednote_login.cjs"
if (-not (Test-Path -LiteralPath $runner)) { throw "本机登录脚本缺失：scripts/rednote/rednote_login.cjs。" }
$loginTaskName = "TravelAgent-RedNote-Login-$env:USERNAME"
$desktopVisible = $false
if ([System.Runtime.InteropServices.RuntimeInformation]::IsOSPlatform([System.Runtime.InteropServices.OSPlatform]::Windows)) {
  Add-Type -TypeDefinition @'
using System;
using System.Text;
using System.Runtime.InteropServices;

public static class RedNoteDesktopProbe {
  [DllImport("kernel32.dll")] private static extern uint GetCurrentThreadId();
  [DllImport("user32.dll")] private static extern IntPtr GetThreadDesktop(uint threadId);
  [DllImport("user32.dll", SetLastError = true)] private static extern IntPtr OpenInputDesktop(uint flags, bool inherit, uint access);
  [DllImport("user32.dll")] private static extern bool CloseDesktop(IntPtr handle);
  [DllImport("user32.dll", CharSet = CharSet.Unicode, EntryPoint = "GetUserObjectInformationW")]
  private static extern bool GetUserObjectInformation(IntPtr handle, int index, StringBuilder value, int length, out int needed);

  private static string DesktopName(IntPtr handle) {
    var value = new StringBuilder(256);
    int needed;
    return handle != IntPtr.Zero && GetUserObjectInformation(handle, 2, value, value.Capacity * 2, out needed)
      ? value.ToString() : null;
  }

  public static bool IsCurrentDesktopInteractive() {
    var input = OpenInputDesktop(0, false, 0x0001);
    if (input == IntPtr.Zero) return false;
    try {
      var currentName = DesktopName(GetThreadDesktop(GetCurrentThreadId()));
      var inputName = DesktopName(input);
      return currentName != null && inputName != null &&
        string.Equals(currentName, inputName, StringComparison.OrdinalIgnoreCase);
    } finally {
      CloseDesktop(input);
    }
  }
}
'@
  $desktopVisible = [RedNoteDesktopProbe]::IsCurrentDesktopInteractive()
}
if ($CheckOnly) {
  Write-Output "RedNote 登录依赖就绪：rednote-mcp@0.2.3、Playwright、Edge。"
  Write-Output "RedNote 桌面状态：$(if ($desktopVisible) { '可见' } else { '隔离或不可用' })。"
  Write-Output "隔离桌面启动：通过当前登录用户的一次性计划任务转交。"
  return
}
if (-not $desktopVisible) {
  if ($InteractiveWorker) {
    Unregister-ScheduledTask -TaskName $loginTaskName -Confirm:$false -ErrorAction SilentlyContinue
    throw "Windows 计划任务未进入可见桌面，已停止登录流程；没有打开隐藏窗口。"
  }

  $existingTask = Get-ScheduledTask -TaskName $loginTaskName -ErrorAction SilentlyContinue
  if ($existingTask) {
    if ($existingTask.State -eq "Running") {
      throw "已有小红书登录任务正在启动或等待确认（$loginTaskName）；为避免重复验证，没有再启动窗口。"
    }
    Unregister-ScheduledTask -TaskName $loginTaskName -Confirm:$false -ErrorAction SilentlyContinue
  }

  try {
    $currentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $powerShellPath = (Get-Process -Id $PID).Path
    $escapedScript = '"' + $PSCommandPath.TrimEnd('\').Replace('"', '\"') + '"'
    $escapedEdge = '"' + $edge.TrimEnd('\').Replace('"', '\"') + '"'
    $escapedDataRoot = '"' + $dataRoot.TrimEnd('\').Replace('"', '\"') + '"'
    $taskArguments = "-NoProfile -ExecutionPolicy Bypass -File $escapedScript -TimeoutSeconds $TimeoutSeconds -EdgeExecutablePath $escapedEdge -DataRoot $escapedDataRoot -InteractiveWorker"
    $taskAction = New-ScheduledTaskAction -Execute $powerShellPath -Argument $taskArguments -WorkingDirectory $root -ErrorAction Stop
    $taskPrincipal = New-ScheduledTaskPrincipal -UserId $currentUser -LogonType Interactive -RunLevel Limited -ErrorAction Stop
    $taskSettings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::FromSeconds($TimeoutSeconds + 180)) -ErrorAction Stop
    Register-ScheduledTask -TaskName $loginTaskName -Action $taskAction -Principal $taskPrincipal -Settings $taskSettings -Description "在已登录桌面打开一次小红书登录窗口" -ErrorAction Stop | Out-Null
    Start-ScheduledTask -TaskName $loginTaskName -ErrorAction Stop
  } catch {
    Unregister-ScheduledTask -TaskName $loginTaskName -Confirm:$false -ErrorAction SilentlyContinue
    throw "无法将小红书登录窗口转交到当前桌面：$($_.Exception.Message)"
  }

  Write-Output "已向当前登录桌面提交一个小红书登录窗口。请在出现的 Edge 页面登录，再回到随 Edge 打开的 PowerShell 窗口输入 YES；重复启动会被拦截。"
  return
}

$originalEnvironment = @{}
foreach ($name in @(
  "APPDATA", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NODE_USE_ENV_PROXY",
  "REDNOTE_PLAYWRIGHT_MODULE", "REDNOTE_COOKIE_MANAGER_MODULE",
  "REDNOTE_COOKIE_PATH", "REDNOTE_EDGE_PATH", "REDNOTE_LOGIN_TIMEOUT", "REDNOTE_PROFILE_DIR"
)) {
  $originalEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}
try {
  $env:APPDATA = Join-Path $dataRoot "artifacts/rednote-appdata"
  $env:HTTP_PROXY = ""
  $env:HTTPS_PROXY = ""
  $env:ALL_PROXY = ""
  $env:NODE_USE_ENV_PROXY = "0"
  $env:REDNOTE_PLAYWRIGHT_MODULE = Join-Path $nodeModules "playwright"
  $env:REDNOTE_COOKIE_MANAGER_MODULE = Join-Path $packageDir "dist/auth/cookieManager.js"
  $env:REDNOTE_COOKIE_PATH = Join-Path $env:USERPROFILE ".mcp/rednote/cookies.json"
  $env:REDNOTE_EDGE_PATH = $edge
  $env:REDNOTE_LOGIN_TIMEOUT = "$TimeoutSeconds"
  $env:REDNOTE_PROFILE_DIR = Join-Path $dataRoot "artifacts/rednote-browser"
  & $node.Source $runner
  if ($LASTEXITCODE -ne 0) { throw "登录或人工确认未完成；Cookie 未更新。" }
} finally {
  foreach ($name in $originalEnvironment.Keys) {
    if ($null -eq $originalEnvironment[$name]) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }
    else { Set-Item "Env:$name" $originalEnvironment[$name] }
  }
  if ($InteractiveWorker) {
    Unregister-ScheduledTask -TaskName $loginTaskName -Confirm:$false -ErrorAction SilentlyContinue
  }
}
