Write-Host "Starting Image Classifier..." -ForegroundColor Green

# Start Python API
$pythonJob = Start-Job -ScriptBlock {
    Set-Location -LiteralPath "$using:PWD\python"
    uvicorn app:app --reload --port 8000
}

# Start Node.js server
$nodeJob = Start-Job -ScriptBlock {
    Set-Location -LiteralPath $using:PWD
    node index.js
}

Write-Host "Python API starting on http://localhost:8000" -ForegroundColor Cyan
Write-Host "Node.js server starting on http://localhost:3000" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop both servers" -ForegroundColor Yellow

try {
    while ($true) {
        Start-Sleep -Seconds 1
        Receive-Job -Job $pythonJob -ErrorAction SilentlyContinue
        Receive-Job -Job $nodeJob -ErrorAction SilentlyContinue
        if ($pythonJob.State -eq 'Failed') {
            Write-Host "Python API failed: $($pythonJob.ChildJobs[0].JobStateInfo.Reason)" -ForegroundColor Red
        }
        if ($nodeJob.State -eq 'Failed') {
            Write-Host "Node.js failed: $($nodeJob.ChildJobs[0].JobStateInfo.Reason)" -ForegroundColor Red
        }
    }
} finally {
    Stop-Job -Job $pythonJob -ErrorAction SilentlyContinue
    Stop-Job -Job $nodeJob -ErrorAction SilentlyContinue
    Remove-Job -Job $pythonJob, $nodeJob -Force -ErrorAction SilentlyContinue
}
