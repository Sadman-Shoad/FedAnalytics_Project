@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run run.bat first to install dependencies.& pause & exit /b 1)
.venv\Scripts\python.exe scripts\setup_data.py
if errorlevel 1 pause
