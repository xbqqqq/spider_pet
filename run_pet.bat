@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=D:\spider-env\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo Starting electronic spider pet ...
echo.
"%PY%" view_pet.py
echo.
echo exited with code %errorlevel%
pause
