param(
  [ValidateRange(1, 65535)][int]$BackendPort = 8000,
  [ValidateRange(1, 65535)][int]$FrontendPort = 5173,
  [switch]$Private
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root
if (-not $PSBoundParameters.ContainsKey('BackendPort') -and $env:BACKEND_PORT) {
  $parsedPort = 0
  if ([int]::TryParse($env:BACKEND_PORT.Trim(), [ref]$parsedPort) -and $parsedPort -ge 1 -and $parsedPort -le 65535) {
    $BackendPort = $parsedPort
  } else {
    throw "环境变量 BACKEND_PORT 无效：$($env:BACKEND_PORT)。请设置 1 到 65535 之间的整数。"
  }
}
if (-not $PSBoundParameters.ContainsKey('FrontendPort')) {
  if ($env:FRONTEND_PORT) {
    $parsedPort = 0
    if ([int]::TryParse($env:FRONTEND_PORT.Trim(), [ref]$parsedPort) -and $parsedPort -ge 1 -and $parsedPort -le 65535) {
      $FrontendPort = $parsedPort
    } else {
      throw "环境变量 FRONTEND_PORT 无效：$($env:FRONTEND_PORT)。请设置 1 到 65535 之间的整数。"
    }
  } elseif ($Private) {
    $FrontendPort = 5174
  }
}

function Find-Command([string]$Name, [switch]$Optional) {
  $command = Get-Command $Name -ErrorAction SilentlyContinue
  if (-not $command -and -not $Optional) { throw "缺少依赖：$Name。请安装后重新运行。" }
  return $command
}

function Test-ListeningPort([int]$Port) {
  $client = [System.Net.Sockets.TcpClient]::new()
  try {
    $task = $client.ConnectAsync("127.0.0.1", $Port)
    return $task.Wait(250) -and $client.Connected
  } catch { return $false }
  finally { $client.Dispose() }
}

$venvPython = Join-Path $root ".venv/Scripts/python.exe"
$pythonExe = if (Test-Path -LiteralPath $venvPython) { $venvPython } else { (Find-Command "python").Source }
& $pythonExe -m scripts.check_runtime
if ($LASTEXITCODE -ne 0) { throw "后端运行依赖检查失败，请先安装 requirements.lock。" }
$node = Find-Command "node"
$npmCmd = Find-Command "npm.cmd" -Optional
$npm = if ($npmCmd) { $npmCmd } else { Find-Command "npm" }
$ollama = Find-Command "ollama" -Optional
if (-not (Test-Path (Join-Path $root "web/package.json"))) { throw "未找到 web/package.json，项目目录不完整。" }
foreach ($port in @($BackendPort, $FrontendPort)) {
  if (Test-ListeningPort $port) { throw "端口 $port 已被占用。请指定其他端口，例如：./scripts/start.ps1 -BackendPort 8010 -FrontendPort 5180" }
}
if ($Private) {
  $tailscale = Find-Command 'tailscale'
  & $npm.Source --prefix (Join-Path $root 'web') run build
  if ($LASTEXITCODE -ne 0) { throw '页面构建失败，未启动私人访问服务。' }
}

New-Item -ItemType Directory -Force -Path (Join-Path $root "data") | Out-Null
$backend = $null
$frontend = $null
$tailscaleConfigured = $false
$hadViteApiTarget = Test-Path Env:VITE_API_TARGET
$previousViteApiTarget = $env:VITE_API_TARGET
try {
  $backend = Start-Process -FilePath $pythonExe -ArgumentList @("-m", "uvicorn", "agent.web.app:app", "--host", "127.0.0.1", "--port", "$BackendPort") -WorkingDirectory $root -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root "data/server.stdout.log") -RedirectStandardError (Join-Path $root "data/server.stderr.log")
  if ($Private) {
    $staticDirectory = '"' + (Join-Path $root 'web/dist').Replace('"', '\"') + '"'
    $frontend = Start-Process -FilePath $pythonExe -ArgumentList @('-m','http.server',"$FrontendPort",'--bind','127.0.0.1','--directory',$staticDirectory) -WorkingDirectory $root -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root 'data/web.stdout.log') -RedirectStandardError (Join-Path $root 'data/web.stderr.log')
  } else {
    $env:VITE_API_TARGET = "http://127.0.0.1:$BackendPort"
    $npmArguments = @("run", "dev", "--", "--host", "127.0.0.1", "--port", "$FrontendPort")
    if ($npm.Source -like "*.ps1") {
      $powershell = (Get-Command "powershell.exe" -ErrorAction SilentlyContinue).Source
      if (-not $powershell) { throw "npm 是 PowerShell 脚本，但未找到 powershell.exe。" }
      $quotedNpm = '"' + $npm.Source.Replace('"', '\"') + '"'
      $npmArguments = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $quotedNpm) + $npmArguments
      $npmPath = $powershell
    } else { $npmPath = $npm.Source }
    $frontend = Start-Process -FilePath $npmPath -ArgumentList $npmArguments -WorkingDirectory (Join-Path $root "web") -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root "data/web.stdout.log") -RedirectStandardError (Join-Path $root "data/web.stderr.log")
  }

  $healthy = $false
  for ($attempt = 0; $attempt -lt 30; $attempt++) {
    if ($backend.HasExited -or $frontend.HasExited) { throw "服务启动失败。请查看 data/server.stderr.log 或 data/web.stderr.log。" }
    try {
      $request = [System.Net.WebRequest]::Create("http://127.0.0.1:$BackendPort/api/health")
      $request.Proxy = $null
      $request.Timeout = 2000
      $response = $request.GetResponse()
      try { if ($response.StatusCode -eq 200) { $healthy = $true; break } } finally { $response.Close() }
    } catch { Start-Sleep -Seconds 1 }
  }
  if (-not $healthy) { throw "后端健康检查超时。请查看 data/server.stderr.log。" }
  if ($Private) {
    & $tailscale.Source serve --bg --yes --https=443 "http://127.0.0.1:$FrontendPort"
    if ($LASTEXITCODE -ne 0) { throw 'Tailscale 私网入口配置失败；请确认客户端已登录。' }
    $tailscaleConfigured = $true
    & $tailscale.Source serve --bg --yes --https=443 --set-path=/api "http://127.0.0.1:$BackendPort/api"
    if ($LASTEXITCODE -ne 0) { throw 'Tailscale 接口转发配置失败。' }
  }
  Write-Host "旅程后端已就绪：http://127.0.0.1:$BackendPort"
  Write-Host "等待前端 http://127.0.0.1:$FrontendPort（Ctrl+C 停止本脚本启动的服务）"
  if (-not $ollama) { Write-Warning "未找到可选依赖 ollama；本地模型状态会显示为不可用。" }
  while (-not $backend.HasExited -and -not $frontend.HasExited) { Start-Sleep -Seconds 1 }
  if ($backend.HasExited) { throw "后端进程已退出。" }
  if ($frontend.HasExited) { throw "前端进程已退出。" }
} finally {
  if ($tailscaleConfigured -and $tailscale) {
    try { & $tailscale.Source serve reset 2>$null | Out-Null } catch { }
  }
  if ($hadViteApiTarget) {
    $env:VITE_API_TARGET = $previousViteApiTarget
  } else {
    Remove-Item Env:VITE_API_TARGET -ErrorAction SilentlyContinue
  }
  foreach ($process in @($frontend, $backend)) {
    if ($process -and -not $process.HasExited) {
      try {
        if ($PSVersionTable.PSVersion.Major -ge 6) {
          $process.Kill($true)
        } else {
          $null = & taskkill.exe /PID $process.Id /T /F 2>$null
        }
        $process.WaitForExit(3000) | Out-Null
      } catch {
        try { $process.Kill(); $process.WaitForExit(3000) | Out-Null } catch { }
      }
    }
  }
}
