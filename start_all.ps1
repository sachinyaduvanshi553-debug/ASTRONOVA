<#
.SYNOPSIS
    Starts all ASTRONOVA infrastructure (native Redis), 11 backend microservices, and Next.js frontend.
    Tracks launched PIDs in logs\astronova_pids.json for safe shutdown via stop_all.ps1.
#>

$ErrorActionPreference = "Continue"
$BaseDir = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
Set-Location $BaseDir

$LogsDir = Join-Path $BaseDir "logs"
if (!(Test-Path $LogsDir)) { New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null }
$PidFile = Join-Path $LogsDir "astronova_pids.json"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ASTRONOVA - FULL PROJECT STARTUP" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Verify Python venv and Node.js
$VenvPython = Join-Path $BaseDir "venv\Scripts\python.exe"
if (!(Test-Path $VenvPython)) {
    Write-Error "Virtual environment Python not found at $VenvPython"
    exit 1
}

$NodeCmd = Get-Command node -ErrorAction SilentlyContinue
$NpmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $NodeCmd -or -not $NpmCmd) {
    Write-Error "Node.js or npm.cmd not found in PATH."
    exit 1
}

$FrontendDir = Join-Path $BaseDir "frontend"
if (!(Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "[Frontend] Installing npm dependencies via lockfile..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    & npm.cmd ci
    Pop-Location
}

# Helper to check if a port is already listening
function Get-PortPid {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) { return $conn.OwningProcess }
    return $null
}

$Tracked = @{}
if (Test-Path $PidFile) {
    try {
        $existing = Get-Content $PidFile -Raw | ConvertFrom-Json
        foreach ($prop in $existing.PSObject.Properties) {
            $Tracked[$prop.Name] = $prop.Value
        }
    } catch {}
}

# 2. Start Native Redis if available
$RedisExe = Join-Path $BaseDir "infra\redis\redis-server.exe"
$RedisPort = 6379
$existingRedisPid = Get-PortPid -Port $RedisPort
if ($existingRedisPid) {
    Write-Host "[Infra] Redis already listening on port $RedisPort (PID $existingRedisPid) - reusing." -ForegroundColor Green
    $Tracked["redis"] = @{ port = $RedisPort; pid = $existingRedisPid; managed = $false }
} elseif (Test-Path $RedisExe) {
    Write-Host "[Infra] Starting native Redis on port $RedisPort..." -ForegroundColor Yellow
    $proc = Start-Process -FilePath $RedisExe -WorkingDirectory (Split-Path $RedisExe) -WindowStyle Minimized -PassThru
    $Tracked["redis"] = @{ port = $RedisPort; pid = $proc.Id; managed = $true }
    Start-Sleep -Seconds 1
} else {
    Write-Host "[Infra] Native Redis binary not found; services will use fallback where supported." -ForegroundColor DarkYellow
}

# 3. Backend Microservices (ordered: core/leaf services first, then gateway, then copilot/notifications)
$Services = @(
    @{ Name = "ingestion";      Port = 8001; Health = "/api/v1/ingest/health" },
    @{ Name = "processing";     Port = 8002; Health = "/api/v1/process/health" },
    @{ Name = "features";       Port = 8003; Health = "/api/v1/features/health" },
    @{ Name = "forecasting";    Port = 8004; Health = "/api/v1/forecast/health" },
    @{ Name = "xai";            Port = 8005; Health = "/api/v1/xai/health" },
    @{ Name = "earth_impact";   Port = 8006; Health = "/api/v1/impact/health" },
    @{ Name = "satellite_risk"; Port = 8007; Health = "/api/v1/satellite/health" },
    @{ Name = "rag";            Port = 8008; Health = "/api/v1/rag/health" },
    @{ Name = "notifications";  Port = 8010; Health = "/api/v1/notify/health" },
    @{ Name = "gateway";        Port = 8000; Health = "/" },
    @{ Name = "copilot";        Port = 8009; Health = "/api/v1/copilot/health" }
)

foreach ($svc in $Services) {
    $name = $svc.Name
    $port = $svc.Port
    $existingPid = Get-PortPid -Port $port
    if ($existingPid) {
        Write-Host "[Backend] $name already listening on port $port (PID $existingPid) - skipping." -ForegroundColor Green
        if (-not $Tracked.ContainsKey($name)) {
            $Tracked[$name] = @{ port = $port; pid = $existingPid; managed = $false }
        }
        continue
    }

    Write-Host "[Backend] Starting $name on port $port..." -ForegroundColor Cyan
    $cmd = "`$env:OPENBLAS_NUM_THREADS='1'; `$env:MKL_NUM_THREADS='1'; `$env:OMP_NUM_THREADS='1'; `$env:NUMEXPR_NUM_THREADS='1'; `$env:PYTHONPATH='$BaseDir;$BaseDir\shared'; Set-Location '$BaseDir'; & '$VenvPython' -m uvicorn services.$name.main:app --host 0.0.0.0 --port $port"
    $proc = Start-Process powershell.exe -ArgumentList @("-NoExit", "-Command", $cmd) -WindowStyle Minimized -PassThru
    $Tracked[$name] = @{ port = $port; pid = $proc.Id; managed = $true }
    Start-Sleep -Milliseconds 600
}

# 4. Frontend (Next.js on port 3000)
$FePort = 3000
$existingFePid = Get-PortPid -Port $FePort
if ($existingFePid) {
    Write-Host "[Frontend] Next.js already listening on port $FePort (PID $existingFePid) - skipping." -ForegroundColor Green
    if (-not $Tracked.ContainsKey("frontend")) {
        $Tracked["frontend"] = @{ port = $FePort; pid = $existingFePid; managed = $false }
    }
} else {
    Write-Host "[Frontend] Starting Next.js dev server on port $FePort..." -ForegroundColor Cyan
    $feCmd = "cd /d `"$FrontendDir`" && npm.cmd run dev"
    $proc = Start-Process cmd.exe -ArgumentList @("/k", $feCmd) -WindowStyle Minimized -PassThru
    $Tracked["frontend"] = @{ port = $FePort; pid = $proc.Id; managed = $true }
}

# Save tracked PIDs
$Tracked | ConvertTo-Json -Depth 4 | Set-Content -Path $PidFile -Encoding UTF8

Write-Host ""
Write-Host "Waiting for services to initialize (18 seconds)..." -ForegroundColor Yellow
Start-Sleep -Seconds 18

Write-Host ""
& (Join-Path $BaseDir "health_check.ps1")
