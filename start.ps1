$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env. Add your GEMINI_API_KEY, then run this script again." -ForegroundColor Yellow
    notepad .env
    exit
}
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3.11 -m venv .venv
}
& ".venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "from TTS.api import TTS" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Coqui TTS is not installed in this environment. Installing XTTS dependencies..." -ForegroundColor Yellow
    pip install -r requirements-voice.txt
}
Write-Host "Starting HOLO_AI at http://127.0.0.1:8000" -ForegroundColor Cyan
python main.py
