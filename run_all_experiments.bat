@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run run.bat once first.& pause & exit /b 1)
echo The full E1-E5 matrix can take many hours on CPU.
set /p ROUNDS=Rounds per run [10]:
if "%ROUNDS%"=="" set ROUNDS=10
set /p SEEDS=Random seeds, comma-separated [42]:
if "%SEEDS%"=="" set SEEDS=42
.venv\Scripts\python.exe scripts\run_all_experiments.py --rounds %ROUNDS% --seeds %SEEDS%
pause
