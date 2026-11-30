<#
.SYNOPSIS
    Reports status, PID, HTTP health, and response time for all ASTRONOVA services.
#>

$Services = @(
    @{ Name = "gateway";        Port = 8000; Path = "/" },
    @{ Name = "ingestion";      Port = 8001; Path = "/api/v1/ingest/health" },
    @{ Name = "processing";     Port = 8002; Path = "/api/v1/process/health" },
    @{ Name = "features";       Port = 8003; Path = "/api/v1/features/health" },
    @{ Name = "forecasting";    Port = 8004; Path = "/api/v1/forecast/health" },
    @{ Name = "xai";            Port = 8005; Path = "/api/v1/xai/health" },
    @{ Name = "earth_impact";   Port = 8006; Path = "/api/v1/impact/health" },
    @{ Name = "satellite_risk"; Port = 8007; Path = "/api/v1/satellite/health" },
    @{ Name = "rag";            Port = 8008; Path = "/api/v1/rag/health" },
    @{ Name = "copilot";        Port = 8009; Path = "/api/v1/copilot/health" },
    @{ Name = "notifications";  Port = 8010; Path = "/api/v1/notify/health" },
    @{ Name = "frontend";       Port = 3000; Path = "/" }
)

$Results = foreach ($svc in $Services) {
    $conn = Get-NetTCPConnection -LocalPort $svc.Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    $pidVal = if ($conn) { $conn.OwningProcess } else { "-" }
    $procStatus = if ($conn) { "Listening" } else { "Down" }
    $httpStatus = "-"
    $respMs = "-"
    $errMsg = ""

    if ($conn) {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$($svc.Port)$($svc.Path)" -UseBasicParsing -TimeoutSec 5
            $sw.Stop()
            $httpStatus = "$($resp.StatusCode) OK"
            $respMs = "$($sw.ElapsedMilliseconds) ms"
        } catch {
            $sw.Stop()
            $httpStatus = "Unhealthy"
            $respMs = "$($sw.ElapsedMilliseconds) ms"
            $errMsg = $_.Exception.Message
        }
    } else {
        $errMsg = "Port not listening"
    }

    [PSCustomObject]@{
        Service      = $svc.Name
        Port         = $svc.Port
        PID          = $pidVal
        Process      = $procStatus
        HttpHealth   = $httpStatus
        ResponseTime = $respMs
        Error        = $errMsg
    }
}

$Results | Format-Table -AutoSize
