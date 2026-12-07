param([switch]$Apply, [switch]$Extended, [switch]$WriteReport)
$ErrorActionPreference = 'Stop'
$OutputEncoding = [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if ((Get-Item -LiteralPath $projectRoot -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw '项目根目录是链接，无法安全清理。' }

# Only reproducible project output is eligible. Runtime databases, secrets,
# dependencies, screenshots, source tests and saved trips are deliberately absent.
$relativeTargets = [Collections.Generic.List[string]]::new()
foreach ($name in @('.pytest_cache', '.ruff_cache', 'tmp/npm-cache', 'web/node_modules/.tmp', 'web/node_modules/.vite', 'web/node_modules/.vite-temp')) {
  $relativeTargets.Add($name)
}
if ($Extended) {
  foreach ($name in @(
    '.cache/npm',
    '.cache/npm-rednote/_cacache',
    '.cache/maintenance/cleanroom'
  )) { $relativeTargets.Add($name) }
  $testOutput = Join-Path $projectRoot 'pytest-tmp'
  if (Test-Path -LiteralPath $testOutput) {
    foreach ($folder in Get-ChildItem -LiteralPath $testOutput -Directory -Force) {
      if ($folder.Name -match '^(full\d*|final|run\d+|gate|cache|[cmdrt]\d+)$') {
        $relativeTargets.Add('pytest-tmp/' + $folder.Name)
      }
    }
  }
  $dataDir = Join-Path $projectRoot 'data'
  if (Test-Path -LiteralPath $dataDir) {
    foreach ($entry in Get-ChildItem -LiteralPath $dataDir -File -Force) {
      if ($entry.Name -match '^(\w+-(?:browser|build|unit|visual|prompts|cleanup|backend|frontend|routegap|headroom|multiround|audit|release|final|phases|loop|domains|controller|acceptance|tools|ruff|pytest).*\.log|.*-design-scan\.json|npm-audit\.json|stage6-.*\.db.*)$') {
        $relativeTargets.Add('data/' + $entry.Name)
      }
    }
  }
}
$dataDir = Join-Path $projectRoot 'data'
if (Test-Path -LiteralPath $dataDir) {
  foreach ($folder in Get-ChildItem -LiteralPath $dataDir -Directory -Force) {
    if ($folder.Name -match '^(audit-(complete|full|pytest|targeted)|market-(targeted|full))[-a-z0-9]*$') { $relativeTargets.Add('data/' + $folder.Name) }
  }
}
foreach ($area in @('agent', 'scripts', 'tests')) {
  $pending = [Collections.Generic.Stack[string]]::new()
  $pending.Push((Join-Path $projectRoot $area))
  while ($pending.Count) {
    $current = $pending.Pop()
    foreach ($entry in Get-ChildItem -LiteralPath $current -Directory -Force) {
      if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { continue }
      if ($entry.Name -eq '__pycache__') { $relativeTargets.Add($entry.FullName.Substring($projectRoot.Length + 1)); continue }
      $pending.Push($entry.FullName)
    }
  }
}
$active = @(Get-CimInstance Win32_Process | Where-Object {
  $_.ProcessId -ne $PID -and $_.CommandLine -and $_.CommandLine.IndexOf($projectRoot, [StringComparison]::OrdinalIgnoreCase) -ge 0 -and $_.CommandLine -match '(pytest|browser\.test|vite|uvicorn|agent\.runtime\.worker|desktop\.launcher|TravelAgent|evaluate_travel_prompts|evaluate_group_chat|regression_gate|verify_research_sources)'
})
if ($Apply -and $active.Count) { throw '检测到可能仍在使用项目的服务或测试进程。请先停止后再清理；未删除任何文件。' }

$results = @()
$freeBefore = ([IO.DriveInfo]::new([IO.Path]::GetPathRoot($projectRoot))).AvailableFreeSpace
foreach ($relative in ($relativeTargets | Sort-Object -Unique)) {
  $target = [IO.Path]::GetFullPath((Join-Path $projectRoot $relative))
  if (-not $target.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw "清理路径越界：$relative" }
  if (-not (Test-Path -LiteralPath $target)) { continue }
  try {
    $ancestor = $target
    while ($ancestor -and $ancestor -ne $projectRoot) {
      if ((Get-Item -LiteralPath $ancestor -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw '路径包含链接，已保留' }
      $ancestor = [IO.Path]::GetDirectoryName($ancestor)
    }
    $bytes = 0L
    $pending = [Collections.Generic.Stack[string]]::new()
    $pending.Push($target)
    while ($pending.Count) {
      foreach ($entry in Get-ChildItem -LiteralPath $pending.Pop() -Force) {
        if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw '内容包含链接，已保留' }
        if ($entry.PSIsContainer) { $pending.Push($entry.FullName) } else { $bytes += $entry.Length }
      }
    }
    $action = 'preview'
    if ($Apply) {
      Remove-Item -LiteralPath $target -Recurse -Force
      if (Test-Path -LiteralPath $target) { throw '删除未完成' }
      $action = 'removed'
    }
    $results += [pscustomobject]@{ path = $relative; bytes = $bytes; action = $action }
  } catch {
    $results += [pscustomobject]@{ path = $relative; bytes = 0; action = 'kept'; reason = $_.Exception.GetType().Name }
  }
}
$freeAfter = ([IO.DriveInfo]::new([IO.Path]::GetPathRoot($projectRoot))).AvailableFreeSpace
$report = [pscustomobject]@{ applied = [bool]$Apply; extended = [bool]$Extended; checked_at = [DateTime]::UtcNow.ToString('o'); free_bytes_change = $freeAfter - $freeBefore; items = $results }
$results | Format-Table path, bytes, action
if ($Apply -or $WriteReport) {
  $reportDirectory = Join-Path $projectRoot 'artifacts/maintenance'
  [IO.Directory]::CreateDirectory($reportDirectory) | Out-Null
  $reportPath = Join-Path $reportDirectory ('cleanup-' + [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fff') + '.json')
  [IO.File]::WriteAllText($reportPath, ($report | ConvertTo-Json -Depth 5), [Text.UTF8Encoding]::new($false))
  Write-Output "清理记录：$reportPath"
} else {
  Write-Output '预览模式：未删除任何文件，也未写入清理记录（传入 -Apply 或 -WriteReport 可生成记录）。'
}
Write-Output "本轮删除文件逻辑字节数：$(($results | Where-Object action -eq 'removed' | Measure-Object bytes -Sum).Sum)；磁盘空闲变化：$($report.free_bytes_change)"
