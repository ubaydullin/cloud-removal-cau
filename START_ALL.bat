@echo off
REM ============================================
REM  TeamB Cloud Removal - start backend + frontend
REM ============================================
cd /d "%~dp0"

echo [1/2] Starting backend (http://127.0.0.1:8000) ...
start "CloudRemoval backend" /min /d backend cmd /c ".venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000"

echo [2/2] Starting frontend (http://localhost:5173) ...
cd frontend
start "CloudRemoval frontend" /min cmd /c "npm run dev"

timeout /t 8 >nul
echo.
echo   Open in browser:  http://localhost:5173
echo   Backend status:   http://127.0.0.1:8000/api/status
echo.
start http://localhost:5173
