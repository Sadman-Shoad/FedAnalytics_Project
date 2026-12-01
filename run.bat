@echo off
setlocal
cd /d "%~dp0"
title FedAnalytics Research Platform

if not exist "requirements.txt" (
 echo ERROR: Please place run.bat in the FedAnalytics_Project folder.
 goto :error
)

if exist ".venv\Scripts\python.exe" goto :python_ready
where py >nul 2>nul
if errorlevel 1 (
 echo Python launcher missing. Install Python 3.11 and retry.
 goto :error
)
py -3.11 --version >nul 2>nul
if errorlevel 1 (
 echo Python 3.11 missing. Install Python 3.11 and retry.
 goto :error
)
echo [1/4] Creating environment...
py -3.11 -m venv .venv
if errorlevel 1 goto :error

:python_ready
echo [2/4] Checking dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :error
".venv\Scripts\python.exe" scripts\check_environment.py
if errorlevel 1 goto :error

echo [3/4] Checking dataset on this computer...
".venv\Scripts\python.exe" scripts\check_dataset.py
if not errorlevel 1 goto :start_app

echo Existing dataset not usable here. Preparing from local data\raw folders...
if not exist "data\raw\metadata" (
 echo ERROR: Missing data\raw\metadata
 goto :error
)
if not exist "data\raw\small" (
 echo ERROR: Missing data\raw\small
 goto :error
)
".venv\Scripts\python.exe" scripts\setup_data.py
if errorlevel 1 goto :error

:start_app
echo [4/4] Opening dashboard at http://127.0.0.1:5000
start "" "http://127.0.0.1:5000"
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo FedAnalytics could not start. Read the message above.
pause
exit /b 1
