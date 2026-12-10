@echo off
title GraphShield-Zero — Start All Servers
color 0A
echo.
echo  ============================================
echo    GraphShield-Zero — Starting Servers...
echo  ============================================
echo.

echo  [1/2] Starting FastAPI Backend on port 8000...
start "GraphShield Backend" cmd /k "C:\Users\mamat\anaconda3\condabin\conda.bat run -n graphshield uvicorn app.main:app --reload --port 8000 --host 0.0.0.0 --app-dir backend"

timeout /t 5 /nobreak >nul

echo  [2/2] Starting React Frontend on port 3000...
start "GraphShield Frontend" cmd /k "cd /d c:\Users\mamat\OneDrive\Documents\GraphShield-Zero\frontend && npm run dev -- --host"

timeout /t 5 /nobreak >nul

echo.
echo  ============================================
echo   BOTH SERVERS STARTED!
echo  ============================================
echo.
echo   Dashboard  : http://localhost:3000
echo   API Docs   : http://localhost:8000/docs
echo   Login with : graphshield / graphshield
echo.
echo   Keep this window open while presenting!
echo  ============================================
pause
