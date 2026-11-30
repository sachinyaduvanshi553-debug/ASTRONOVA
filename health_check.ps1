<#
.SYNOPSIS
    Deep health check for ASTRONOVA services, ML models, and infrastructure.
    Distinguishes listening port, HTTP response, model load state, and DB/Redis connectivity.
#>

$BaseDir = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }

Write-Host "=== INFRASTRUCTURE ===" -ForegroundColor Cyan
$InfraPorts = @(
    @{ Name = "PostgreSQL"; Port = 5432 },
    @{ Name = "Redis";      Port = 6379 },
    @{ Name = "MLflow";     Port = 5000 },
    @{ Name = "Prometheus"; Port = 9090 },
    @{ Name = "Kafka";      Port = 9092 }
)

foreach ($inf in $InfraPorts) {
    $conn = Get-NetTCPConnection -LocalPort $inf.Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) {
        $extra = ""
        if ($inf.Name -eq "Redis") {
            $cli = Join-Path $BaseDir "infra\redis\redis-cli.exe"
            if (Test-Path $cli) {
                $pong = & $cli ping 2>$null
                $extra = " (PING=$pong)"
            }
        }
        Write-Host ("  [UP]   {0,-12} Port {1} (PID {2}){3}" -f $inf.Name, $inf.Port, $conn.OwningProcess, $extra) -ForegroundColor Green
    } else {
        Write-Host ("  [DOWN] {0,-12} Port {1} (Not running)" -f $inf.Name, $inf.Port) -ForegroundColor DarkYellow
    }
}

Write-Host ""
Write-Host "=== APPLICATION SERVICES ===" -ForegroundColor Cyan
& (Join-Path $BaseDir "check_status.ps1")

Write-Host "=== DEEP HEALTH DETAILS ===" -ForegroundColor Cyan
try {
    $fc = Invoke-RestMethod -Uri "http://127.0.0.1:8004/api/v1/forecast/health" -TimeoutSec 5
    Write-Host "  Forecasting : status=$($fc.status), device=$($fc.device), models_loaded=$($fc.models_loaded), features=$($fc.feature_count)" -ForegroundColor Green
} catch {
    Write-Host "  Forecasting : unavailable ($($_.Exception.Message))" -ForegroundColor Red
}

try {
    $cp = Invoke-RestMethod -Uri "http://127.0.0.1:8009/api/v1/copilot/health" -TimeoutSec 5
    Write-Host "  Copilot     : status=$($cp.status), gemini_available=$($cp.gemini_available), ollama_url=$($cp.ollama_url)" -ForegroundColor Green
} catch {
    Write-Host "  Copilot     : unavailable ($($_.Exception.Message))" -ForegroundColor Red
}
