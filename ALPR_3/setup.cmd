@echo off
setlocal
cd /d "%~dp0"
if exist "runtime\python.exe" goto compile
if exist ".venv\Scripts\python.exe" goto install
where py >nul 2>nul
if errorlevel 1 goto regular
py -3.12 -m venv .venv
if errorlevel 1 goto fail
goto install
:regular
python -m venv .venv
if errorlevel 1 goto fail
:install
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto fail
:compile
call src\build.cmd
if errorlevel 1 goto fail
echo ALPR.exe is ready.
exit /b 0
:fail
echo Build failed. Install Python 3.12 x64 and .NET Framework 4.8. See README.txt.
pause
exit /b 1
