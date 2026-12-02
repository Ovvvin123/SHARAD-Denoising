param([int]$Port = 8765, [switch]$NoBrowser, [switch]$Gallery)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
# SHARAD_PYTHON can point at the interpreter of the project environment
$pythonPath = $env:SHARAD_PYTHON
if (-not $pythonPath -or -not (Test-Path -LiteralPath $pythonPath)) {
    $pythonPath = (Get-Command python -ErrorAction Stop).Source
}
$editorUrl = "http://127.0.0.1:$Port"
$ready = $false
try {
    $health = Invoke-RestMethod -Uri "$editorUrl/api/health" -TimeoutSec 2
    if ($health.service -eq 'radar-roi-editor' -and -not $health.fixture) { $ready = $true }
} catch { }
if (-not $ready) {
    $runtimeDir = Join-Path $projectRoot 'outputs\roi_editor_runtime'
    New-Item -ItemType Directory -Path $runtimeDir -Force | Out-Null
    $serverProcess = Start-Process -FilePath $pythonPath -ArgumentList @('-m', 'roi_editor.app', '--port', "$Port") -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runtimeDir 'server.log') -RedirectStandardError (Join-Path $runtimeDir 'server_error.log')
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Milliseconds 400
        $serverProcess.Refresh()
        if ($serverProcess.HasExited) { throw "Server exited. See $runtimeDir\server_error.log" }
        try {
            $health = Invoke-RestMethod -Uri "$editorUrl/api/health" -TimeoutSec 2
            if ($health.service -eq 'radar-roi-editor' -and -not $health.fixture) { $ready = $true; break }
        } catch { }
    }
    if (-not $ready) { throw "Editor is not ready. See $runtimeDir\server_error.log" }
    $serverProcess.Id | Set-Content -LiteralPath (Join-Path $runtimeDir 'server.pid')
}
Write-Output "Radar ROI editor: $editorUrl"
if (-not $NoBrowser) {
    $openUrl = if ($Gallery) { "$editorUrl/gallery" } else { $editorUrl }
    Start-Process $openUrl
}
