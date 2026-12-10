@echo off
REM ============================================================
REM GraphShield-Zero — Start All Services
REM Run this from the project root directory
REM ============================================================

echo.
echo  ================================================================
echo   GraphShield-Zero — Startup Script
echo  ================================================================
echo.

REM Check if we're in the right directory
if not exist "backend\app\main.py" (
    echo [ERROR] Run this script from the GraphShield-Zero root directory!
    pause
    exit /b 1
)

echo [1/2] Starting FastAPI Backend on http://localhost:8000 ...
start "GraphShield Backend" cmd /k "C:\Users\mamat\anaconda3\condabin\conda.bat run -n graphshield uvicorn app.main:app --reload --port 8000 --app-dir backend"

timeout /t 3 /nobreak > nul

echo [2/2] Starting React Frontend on http://localhost:3000 ...
start "GraphShield Frontend" cmd /k "cd frontend && npm run dev"

echo.
echo  ================================================================
echo   Both services starting...
echo   Backend  : http://localhost:8000
echo   Frontend : http://localhost:3000
echo   API Docs : http://localhost:8000/docs
echo   Password : graphshield
echo  ================================================================
echo.
echo  Press any key to exit this window (services keep running)
pause > nul
