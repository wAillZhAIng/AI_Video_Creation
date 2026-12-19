#requires -Version 5.1
<#
  One-click native launcher (Windows). Linux: ./start.sh   macOS: start.command
  - checks Python 3.12+ and Node.js 18+
  - creates/reuses .venv and installs backend/requirements-portable.txt
  - builds frontend/dist when missing or older than the frontend sources
  - copies .env.example -> .env when missing, loads .env
  - starts the backend (python -m app, portable mode serves frontend/dist)
  - opens the browser at http://APP_HOST:APP_PORT (default 127.0.0.1:8765)
  Docker users keep using: docker compose up -d
#>
[CmdletBinding()]
param([switch]$NoBrowser, [switch]$SkipInstall)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location $Root

function Fail([string]$Message) { Write-Host "[启动失败] $Message" -ForegroundColor Red; exit 1 }
function Info([string]$Message) { Write-Host "[VideoFactory] $Message" -ForegroundColor Cyan }

# ---- Python 3.12+ -------------------------------------------------------
function Test-Python([string[]]$Command) {
    try {
        $exe = $Command[0]; $rest = @(); if ($Command.Count -gt 1) { $rest = $Command[1..($Command.Count - 1)] }
        # No double quotes inside -c: Windows PowerShell 5.1 mangles them for native commands.
        & $exe @rest -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}
$VenvPython = Join-Path $Root '.venv\Scripts\python.exe'
$venvOk = (Test-Path $VenvPython) -and (Test-Python @($VenvPython))
if ($venvOk) { try { & $VenvPython -m pip --version 2>$null | Out-Null; $venvOk = ($LASTEXITCODE -eq 0) } catch { $venvOk = $false } }
if (-not $venvOk) {
    $basePython = $null
    foreach ($candidate in @(@('py', '-3.13'), @('py', '-3.12'), @('python'), @('python3'))) {
        if ((Get-Command $candidate[0] -ErrorAction SilentlyContinue) -and (Test-Python $candidate)) { $basePython = $candidate; break }
    }
    if (-not $basePython) { Fail '需要 Python 3.12 或更高版本：https://www.python.org/downloads/ （安装时勾选 Add to PATH）' }
    # Never delete an existing .venv automatically (it may be a Linux/macOS layout or hold user packages).
    if (Test-Path (Join-Path $Root '.venv')) { Fail "现有 .venv 不可用（不是 Windows 的 Python 3.12+ 环境或缺少 pip）。确认后手动删除 $(Join-Path $Root '.venv') 再运行" }
    Info ('创建虚拟环境 .venv（' + ($basePython -join ' ') + '）')
    $exe = $basePython[0]; $rest = @(); if ($basePython.Count -gt 1) { $rest = $basePython[1..($basePython.Count - 1)] }
    & $exe @rest -m venv (Join-Path $Root '.venv')
    if ($LASTEXITCODE -ne 0) { Remove-Item -Recurse -Force (Join-Path $Root '.venv') -ErrorAction SilentlyContinue; Fail '创建 .venv 失败' }
}

# ---- Node.js 18+ ----------------------------------------------------------
$node = Get-Command node -ErrorAction SilentlyContinue
$npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $node -or -not $npm) { Fail '需要 Node.js 18 或更高版本（含 npm）：https://nodejs.org/' }
$nodeMajor = [int]((& node -p "process.versions.node.split('.')[0]").Trim())
if ($nodeMajor -lt 18) { Fail "Node.js 版本过低（$nodeMajor），需要 18 或更高" }

# ---- Backend dependencies (re-installed only when requirement files change)
$requirements = Join-Path $Root 'backend\requirements-portable.txt'
$extras = @('numpy', 'opencv-python-headless>=4.10')
$stamp = Join-Path $Root '.venv\.video-factory-requirements'
$hashInput = (Get-Content -Raw $requirements) + (Get-Content -Raw (Join-Path $Root 'backend\requirements.txt')) + ($extras -join ';')
$sha = [Security.Cryptography.SHA256]::Create()
$wanted = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($hashInput))) -replace '-', ''
if (-not $SkipInstall -and (-not (Test-Path $stamp) -or (Get-Content -Raw $stamp).Trim() -ne $wanted)) {
    Info '安装后端依赖（首次较慢）'
    & $VenvPython -m pip install --disable-pip-version-check -q --upgrade pip
    & $VenvPython -m pip install --disable-pip-version-check -r $requirements @extras
    if ($LASTEXITCODE -ne 0) { Fail '后端依赖安装失败，请检查网络或 pip 镜像' }
    Set-Content -NoNewline -Encoding ASCII $stamp $wanted
}

# ---- Frontend build ---------------------------------------------------------
$frontend = Join-Path $Root 'frontend'
$index = Join-Path $frontend 'dist\index.html'
$needBuild = -not (Test-Path $index)
if (-not $needBuild) {
    $built = (Get-Item $index).LastWriteTimeUtc
    $sources = @(Get-ChildItem -Recurse -File (Join-Path $frontend 'src'), (Join-Path $frontend 'public') -ErrorAction SilentlyContinue) +
        @(Get-ChildItem -File $frontend | Where-Object { $_.Name -match '^(package(-lock)?\.json|index\.html|vite\.config\.ts|tsconfig.*\.json|tailwind\.config\.ts|postcss\.config\.(js|cjs|mjs))$' })
    $needBuild = [bool]($sources | Where-Object { $_.LastWriteTimeUtc -gt $built } | Select-Object -First 1)
}
if ($needBuild) {
    Push-Location $frontend
    try {
        $lock = Join-Path $frontend 'package-lock.json'; $installed = Join-Path $frontend 'node_modules\.package-lock.json'
        if (-not (Test-Path $installed) -or (Get-Item $lock).LastWriteTimeUtc -gt (Get-Item $installed).LastWriteTimeUtc) {
            Info '安装前端依赖（npm ci）'
            & npm.cmd ci --no-audit --no-fund
            if ($LASTEXITCODE -ne 0) { Fail 'npm ci 失败' }
        }
        Info '构建前端（npm run build）'
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { Fail 'npm run build 失败' }
    } finally { Pop-Location }
}

# ---- .env ---------------------------------------------------------------------
$envFile = Join-Path $Root '.env'
if (-not (Test-Path $envFile)) { Copy-Item (Join-Path $Root '.env.example') $envFile; Info '已从 .env.example 创建 .env（可在其中配置模型路径与 GPU）' }
foreach ($line in Get-Content -Encoding UTF8 $envFile) {
    $line = $line.Trim()
    if (-not $line -or $line.StartsWith('#') -or -not $line.Contains('=')) { continue }
    $name, $value = $line.Split('=', 2); $name = $name.Trim(); $value = $value.Trim()
    if ($name -notmatch '^[A-Za-z_][A-Za-z0-9_]*$') { continue }
    if ($value.Length -ge 2 -and $value[0] -eq $value[-1] -and ($value[0] -eq [char]34 -or $value[0] -eq [char]39)) { $value = $value.Substring(1, $value.Length - 2) }
    if (-not (Test-Path "Env:$name")) { Set-Item "Env:$name" $value }
}
# Native mode: the Docker host alias does not resolve outside containers.
if ($env:COMFYUI_BASE_URL) { $env:COMFYUI_BASE_URL = $env:COMFYUI_BASE_URL -replace 'host\.docker\.internal', '127.0.0.1' }
$env:VIDEO_FACTORY_PORTABLE = '1'
$env:PYTHONPATH = Join-Path $Root 'backend'
$env:PYTHONUTF8 = '1'
if (-not $env:APP_HOST) { $env:APP_HOST = '127.0.0.1' }
if (-not $env:APP_PORT) { $env:APP_PORT = '8765' }
$browserHost = if ($env:APP_HOST -in @('0.0.0.0', '::')) { '127.0.0.1' } else { $env:APP_HOST }
$url = "http://${browserHost}:$($env:APP_PORT)/"

# ---- Start ----------------------------------------------------------------------
Info "启动后端：$url （按 Ctrl+C 停止）"
$backend = Start-Process -FilePath $VenvPython -ArgumentList @('-m', 'app') -WorkingDirectory $Root -NoNewWindow -PassThru
try {
    $ready = $false
    for ($i = 0; $i -lt 120 -and -not $backend.HasExited; $i++) {
        try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 ($url + 'api/health') | Out-Null; $ready = $true; break } catch { Start-Sleep -Milliseconds 500 }
    }
    if ($backend.HasExited) { Fail "后端已退出（代码 $($backend.ExitCode)），请查看上方日志" }
    if ($ready) { Info "已就绪：$url" } else { Info "后端仍在启动，请稍后手动打开 $url" }
    if ($ready -and -not $NoBrowser -and $env:VIDEO_FACTORY_NO_BROWSER -ne '1') { Start-Process $url }
    Wait-Process -Id $backend.Id
} finally {
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue }
}
exit $backend.ExitCode
