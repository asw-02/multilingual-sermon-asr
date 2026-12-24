param([switch]$Browser)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if ($Browser) {
    try {
        $running = Invoke-RestMethod 'http://127.0.0.1:8765/api' -TimeoutSec 2
        if ($running.models) { Start-Process 'http://127.0.0.1:8765'; exit 0 }
    } catch {}
}
if (-not $env:SERMON_OLLAMA) {
    $env:SERMON_OLLAMA = 'http://127.0.0.1:11438'
    if ($env:SERMON_GPU -eq '1' -or (Test-Path '.models/ollama-gpu')) {
        docker compose -f compose.yaml -f compose.gpu.yaml up -d qwen
    } else {
        docker compose up -d qwen
    }
    if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop first.' }
}
$env:HF_HUB_OFFLINE='1'
$cuda = "$HOME\AppData\Local\Programs\Python\Python311\Lib\site-packages\torch\lib"
if ((Test-Path "$cuda\cudnn64_9.dll") -and (Get-Command cublas64_12.dll -ErrorAction SilentlyContinue)) {
    $env:PATH = "$cuda;$env:PATH"
    $env:SERMON_CUDNN_DIR = $cuda
    if (!$env:SERMON_DEVICE) { $env:SERMON_DEVICE = 'cuda' }
}
if ($env:INDIC_CHECKPOINT -and !(Test-Path $env:INDIC_CHECKPOINT)) { throw 'INDIC_CHECKPOINT was not found.' }
Write-Host 'Sermon Archive: http://127.0.0.1:8765'
if ($Browser) {
    Start-Job -ScriptBlock {
        for ($i=0; $i -lt 40; $i++) {
            try {
                if ((Invoke-RestMethod 'http://127.0.0.1:8765/api' -TimeoutSec 1).models) {
                    Start-Process 'http://127.0.0.1:8765'
                    break
                }
            } catch {}
            Start-Sleep -Seconds 1
        }
    } | Out-Null
}
& .venv/Scripts/python.exe -X utf8 -m uvicorn sermon.server:app --host 127.0.0.1 --port 8765
exit $LASTEXITCODE
