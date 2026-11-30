<#
.SYNOPSIS
    Stops ONLY the ASTRONOVA processes launched by start_all.ps1 (tracked in logs\astronova_pids.json).
    Never terminates unrelated Python or Node.js processes.
#>

$BaseDir = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$PidFile = Join-Path $BaseDir "logs\astronova_pids.json"

if (!(Test-Path $PidFile)) {
    Write-Host "No tracked PID file found at $PidFile. Nothing to stop." -ForegroundColor Yellow
    exit 0
}

$tracked = Get-Content $PidFile -Raw | ConvertFrom-Json

function Stop-ProcessTree {
    param([int]$ParentId)
    $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $ParentId" -ErrorAction SilentlyContinue
    foreach ($child in $children) {
        Stop-ProcessTree -ParentId $child.ProcessId
    }
    Stop-Process -Id $ParentId -Force -ErrorAction SilentlyContinue
}

foreach ($prop in $tracked.PSObject.Properties) {
    $name = $prop.Name
    $info = $prop.Value
    if ($info.managed -eq $true -and $info.pid) {
        $p = Get-Process -Id $info.pid -ErrorAction SilentlyContinue
        if ($p) {
            Write-Host "Stopping $name (PID $($info.pid), Port $($info.port))..." -ForegroundColor Cyan
            Stop-ProcessTree -ParentId ([int]$info.pid)
        } else {
            Write-Host "$name (PID $($info.pid)) already stopped." -ForegroundColor DarkGray
        }
        # Also stop listener on that port if it was spawned as a child
        $conn = Get-NetTCPConnection -LocalPort $info.port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($conn -and $conn.OwningProcess -ne $info.pid) {
            Stop-ProcessTree -ParentId ([int]$conn.OwningProcess)
        }
    } else {
        Write-Host "Skipping $name (not managed by start_all.ps1)." -ForegroundColor DarkGray
    }
}

Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "ASTRONOVA managed services stopped." -ForegroundColor Green
