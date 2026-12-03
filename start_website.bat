@echo off
title ParkinsonXAI Launcher
echo ==========================================
echo    Starting ParkinsonXAI Platform
echo ==========================================

set "ROOT=%~dp0"
if exist "%ROOT%ParkinsonXAI-main" (
    set "REPO=%ROOT%ParkinsonXAI-main"
) else (
    set "REPO=%ROOT%"
)

REM Detect python executable
set "PY_CMD=python"
where python >nul 2>nul
if %errorlevel% neq 0 (
    if exist "%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe" (
        set "PY_CMD=%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe"
    )
)

echo [1/3] Starting FastAPI Backend on port 8000...
start "ParkinsonXAI Backend" cmd /k cd /d "%REPO%\backend" ^&^& "%PY_CMD%" -m uvicorn main:app --host 0.0.0.0 --port 8000

echo [2/3] Starting Vite Frontend on port 5173...
start "ParkinsonXAI Frontend" cmd /k cd /d "%REPO%\frontend" ^&^& npm run dev

echo [3/3] Opening browser at http://localhost:5173...
timeout /t 4 >nul
start http://localhost:5173

echo.
echo All services launched!
echo Frontend : http://localhost:5173
echo Backend  : http://localhost:8000
