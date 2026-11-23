# ============================================================
# ParkinsonXAI - One-Click Website Launcher
# Starts Backend (FastAPI), Frontend (Vite), and opens browser
# ============================================================

$root = $PSScriptRoot
if (Test-Path "$root\ParkinsonXAI-main") {
    $repoRoot = "$root\ParkinsonXAI-main"
} else {
    $repoRoot = $root
}

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "   Starting ParkinsonXAI Platform         " -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# 1. Start Backend in separate window
Write-Host "[1/3] Starting FastAPI Backend on port 8000..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$repoRoot\backend'; python -m uvicorn main:app --host 0.0.0.0 --port 8000"

# 2. Start Frontend in separate window
Write-Host "[2/3] Starting Vite Frontend on port 5173..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$repoRoot\frontend'; npm run dev"

# 3. Wait and open browser
Write-Host "[3/3] Opening browser at http://localhost:5173..." -ForegroundColor Green
Start-Sleep -Seconds 3
Start-Process "http://localhost:5173"

Write-Host "`nAll services launched successfully!" -ForegroundColor Green
Write-Host "Frontend : http://localhost:5173" -ForegroundColor White
Write-Host "Backend  : http://localhost:8000 (API Docs: http://localhost:8000/docs)" -ForegroundColor White
