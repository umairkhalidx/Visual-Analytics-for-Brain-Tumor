@echo off
setlocal
cd /d "%~dp0"

echo Starting Backend (FastAPI on port 8000)...
if exist ".venv\Scripts\python.exe" (
    start "VAD Backend" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000"
) else (
    start "VAD Backend" cmd /k "python -m uvicorn backend.main:app --reload --port 8000"
)

echo Starting Frontend (Vite dev server)...
start "VAD Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo Waiting for backend to be ready...
powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { break } } catch {}; Start-Sleep -Milliseconds 500 }"
start "" "http://localhost:5173"
