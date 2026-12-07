param([switch]$Background)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$dataRoot = if ($env:TRAVEL_AGENT_DATA_ROOT -and $env:TRAVEL_AGENT_DATA_ROOT.Trim()) {
  $env:TRAVEL_AGENT_DATA_ROOT.Trim()
} else {
  $root
}
if ($env:REDNOTE_PROFILE_DIR -and $env:REDNOTE_PROFILE_DIR.Trim()) {
  $rawProfile = $env:REDNOTE_PROFILE_DIR.Trim()
  $browserProfile = if ([IO.Path]::IsPathRooted($rawProfile)) { $rawProfile } else { Join-Path $dataRoot $rawProfile }
} else {
  $browserProfile = Join-Path $dataRoot "artifacts/rednote-browser"
}
$browserProfileParent = Split-Path -Parent $browserProfile
if ($browserProfileParent) {
  New-Item -ItemType Directory -Force -Path $browserProfileParent | Out-Null
}
$endpoint = "http://127.0.0.1:9223"

function Test-SharedBrowser {
  try {
    $request = [System.Net.WebRequest]::Create("$endpoint/json/version")
    $request.Proxy = $null
    $request.Timeout = 1000
    $response = $request.GetResponse()
    try { return $response.StatusCode -eq 200 } finally { $response.Close() }
  } catch { return $false }
}

$hash = [System.Security.Cryptography.SHA256]::Create()
try { $mutexSuffix = [BitConverter]::ToString($hash.ComputeHash([Text.Encoding]::UTF8.GetBytes($browserProfile.ToLowerInvariant()))).Replace("-", "") }
finally { $hash.Dispose() }
$startupMutex = [Threading.Mutex]::new($false, "Local\TravelAgentBrowser-$mutexSuffix")
$startupLocked = $false
try {
  try { $startupLocked = $startupMutex.WaitOne(15000) }
  catch [Threading.AbandonedMutexException] { $startupLocked = $true }
  if (-not $startupLocked) { throw "共享浏览器正在由另一个进程启动，请稍后重试。" }
  if (-not (Test-SharedBrowser)) {
    $lockPath = "$browserProfile.lock"
    if (Test-Path -LiteralPath $lockPath) {
      $lockOwnerAlive = $true
      try {
        $rawLock = Get-Content -LiteralPath $lockPath -Raw -Encoding UTF8 -ErrorAction Stop
        $lockJson = $rawLock | ConvertFrom-Json -ErrorAction Stop
        if (($lockJson.pid -is [int] -or $lockJson.pid -is [long]) -and ([long]$lockJson.pid -gt 0)) {
          $proc = Get-Process -Id ([int]$lockJson.pid) -ErrorAction SilentlyContinue
          $lockMtime = (Get-Item -LiteralPath $lockPath -ErrorAction Stop).LastWriteTimeUtc
          $sameNodeProc = $false
          if ($proc -and $proc.ProcessName -eq "node") {
            $sameNodeProc = try { $proc.StartTime.ToUniversalTime() -le $lockMtime.AddSeconds(5) } catch { $true }
          }
          if (-not $sameNodeProc) {
            if ((Get-Content -LiteralPath $lockPath -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -eq $rawLock) {
              Remove-Item -LiteralPath $lockPath -Force -ErrorAction SilentlyContinue
            }
            $lockOwnerAlive = $false
          }
        }
      } catch {
        $lockOwnerAlive = $true
      }
      if ($lockOwnerAlive -and (Test-Path -LiteralPath $lockPath)) {
        throw "专用浏览器正在由小红书查询或登录脚本使用；请先停止该会话，再打开共享浏览器。"
      }
    }
    $edge = @(
      $env:PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
      "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
      "C:\Program Files\Microsoft\Edge\Application\msedge.exe"
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    if (-not $edge) { throw "未找到 Edge，请设置 PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH。" }
    $trimmedProfile = $browserProfile.TrimEnd('\').Replace('"', '\"')
    $arguments = @(
      "--user-data-dir=`"$trimmedProfile`"",
      "--remote-debugging-address=127.0.0.1",
      "--remote-debugging-port=9223",
      "--no-proxy-server",
      "https://www.xiaohongshu.com/explore"
    )
    $browserWindowStyle = if ($Background) { "Hidden" } else { "Normal" }
    Start-Process -FilePath $edge -ArgumentList $arguments -WindowStyle $browserWindowStyle
    for ($attempt = 0; $attempt -lt 20 -and -not (Test-SharedBrowser); $attempt++) {
      Start-Sleep -Milliseconds 500
    }
    if (-not (Test-SharedBrowser)) { throw "共享浏览器未就绪；请确认旧的专用浏览器已关闭，且端口 9223 可用。" }
  }
} finally {
  if ($startupLocked) { $startupMutex.ReleaseMutex() }
  $startupMutex.Dispose()
}
$env:REDNOTE_CDP_ENDPOINT = $endpoint
Write-Output "共享直连浏览器已就绪；小红书和未指定 profile 的点点共用该窗口的登录。登录过期时请在专用窗口完成验证。"
Write-Output "REDNOTE_CDP_ENDPOINT=$endpoint；从当前终端启动后端，或将该非敏感设置写入本机 .env 后重启后端。"
