@echo off
setlocal

cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
if exist "venv\Scripts\python.exe" set "PYTHON_EXE=venv\Scripts\python.exe"

echo Starting Local Studio Agent from "%CD%"...
start "Local Studio Server" cmd /k "%PYTHON_EXE% server.py"

REM Wait briefly until port 8765 is listening, then open the browser
powershell -NoProfile -Command ^
  "$ok = $false; for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8765/api/state' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch { Start-Sleep -Milliseconds 400 } }; if ($ok) { Start-Process 'http://127.0.0.1:8765' }"

endlocal