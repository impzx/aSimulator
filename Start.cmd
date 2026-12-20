@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (
  python -m asim.web --open
) else (
  py -3 -m asim.web --open
)
if errorlevel 1 pause
