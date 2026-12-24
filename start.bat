@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python virtual muhiti topilmadi.
    echo Avval Python 3.12 ni o'rnating, keyin .venv ni yarating.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
