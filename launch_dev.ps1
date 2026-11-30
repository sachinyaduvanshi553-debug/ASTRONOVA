$BaseDir = $PSScriptRoot
$VenvPython = Join-Path $BaseDir "venv\Scripts\python.exe"

if (!(Test-Path $VenvPython)) {
    throw "Virtual environment Python not found: $VenvPython"
}

$envSettings = @"
`$env:OPENBLAS_NUM_THREADS='1'
`$env:MKL_NUM_THREADS='1'
`$env:OMP_NUM_THREADS='1'
`$env:NUMEXPR_NUM_THREADS='1'
`$env:PYTHONPATH='$BaseDir;$BaseDir\shared'
Set-Location '$BaseDir'
"@

Write-Host "Starting ASTRONOVA services..." -ForegroundColor Cyan

# Gateway
$gwCmd = $envSettings + "& '$VenvPython' -m uvicorn services.gateway.main:app --host 0.0.0.0 --port 8000 --reload --reload-dir '$BaseDir\services' --reload-dir '$BaseDir\shared'"
Start-Process powershell.exe -ArgumentList @("-NoExit", "-Command", $gwCmd)

Start-Sleep -Seconds 3

# Forecasting
$fcCmd = $envSettings + "& '$VenvPython' -m uvicorn services.forecasting.main:app --host 0.0.0.0 --port 8004 --reload --reload-dir '$BaseDir\services' --reload-dir '$BaseDir\shared'"
Start-Process powershell.exe -ArgumentList @("-NoExit", "-Command", $fcCmd)

Start-Sleep -Seconds 3

# Copilot
$cpCmd = $envSettings + "& '$VenvPython' -m uvicorn services.copilot.main:app --host 0.0.0.0 --port 8009 --reload --reload-dir '$BaseDir\services' --reload-dir '$BaseDir\shared'"
Start-Process powershell.exe -ArgumentList @("-NoExit", "-Command", $cpCmd)

Start-Sleep -Seconds 3

# Frontend: use npm.cmd through cmd.exe
$frontendDir = Join-Path $BaseDir "frontend"
$frontendCmd = "cd /d `"$frontendDir`" && npm.cmd run dev"
Start-Process cmd.exe -ArgumentList @("/k", $frontendCmd)

Write-Host ""
Write-Host "Startup commands submitted." -ForegroundColor Green
Write-Host "UI          : http://localhost:3000"
Write-Host "Gateway     : http://localhost:8000/docs"
Write-Host "Forecasting : http://localhost:8004/docs"
Write-Host "Copilot     : http://localhost:8009/docs"
