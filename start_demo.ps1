# Starts the M8 demo server (127.0.0.1:8000) and opens it in the browser.
# Run from the repo root: .\start_demo.ps1

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

& "$RepoRoot\.venv\Scripts\Activate.ps1"

# Agents are loaded lazily (on first request), so the server itself starts
# fast; open the browser shortly after launching it instead of waiting on it.
Start-Job -ScriptBlock { Start-Sleep -Seconds 2; Start-Process "http://127.0.0.1:8000" } | Out-Null

uvicorn demo.server:app --host 127.0.0.1 --port 8000
