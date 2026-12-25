@echo off
title LungCheck website - keep this window open
cd /d "%~dp0"
set "URL=http://127.0.0.1:5000/"
set "PY=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not exist "%PY%" set "PY=python"

rem Already running? Then only open the browser.
curl -s -o nul --max-time 2 %URL% && (
  if not defined LUNGCHECK_NO_BROWSER start "" %URL%
  exit /b 0
)

echo Starting the website. Your browser will open when it is ready.
echo Keep this window open while you use the site. Close it to stop the site.
echo.
if not defined LUNGCHECK_NO_BROWSER start "" /min cmd /c "curl -s -o nul --retry 90 --retry-delay 1 --retry-connrefused %URL% && start %URL%"
"%PY%" app\app.py
echo.
echo The website has stopped. If there is an error above, copy it and ask for help.
pause