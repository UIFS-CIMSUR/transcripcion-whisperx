@echo off
chcp 65001 >nul
echo.
rem Busca Python en este orden: WHISPERX_PYTHON en .env, .venv del proyecto, python del sistema
set "PY="
if exist "%~dp0.env" for /f "usebackq tokens=1,* delims==" %%A in ("%~dp0.env") do if /i "%%A"=="WHISPERX_PYTHON" set "PY=%%~B"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY set "PY=python"
"%PY%" "%~dp0transcribir.py"
echo.
set /p "_=Presiona Enter para cerrar esta ventana..."
