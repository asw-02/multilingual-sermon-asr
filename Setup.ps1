param([switch]$Indic)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Invoke-SetupStep {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Program $Arguments" }
}
Get-Command ffmpeg,docker | Select-Object Name, Source
if (!(Test-Path .venv/Scripts/python.exe)) {
    Invoke-SetupStep py @('-3.11','-m','venv','.venv')
}
$python = '.venv/Scripts/python.exe'
Invoke-SetupStep $python @('-m','pip','install','-r','requirements-sermon.txt')
$models = @('-m','sermon.setup_models')
if ($Indic) {
    $models += '--indic'
    Invoke-SetupStep docker @('build','-t','sermon-indicconformer:local','indic')
}
Invoke-SetupStep $python $models
Invoke-SetupStep docker @('compose','up','-d','qwen')
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    try {
        $null = Invoke-RestMethod 'http://127.0.0.1:11438/api/tags' -TimeoutSec 2
        break
    } catch {
        if ($attempt -eq 59) { throw 'Ollama did not start. Check docker compose logs qwen.' }
        Start-Sleep -Seconds 1
    }
}
Invoke-SetupStep docker @('compose','exec','-T','qwen','ollama','pull','qwen3:14b-q4_K_M')
Write-Host 'Ready. Run SermonArchive.cmd to launch the app.'
