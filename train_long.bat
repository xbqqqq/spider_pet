@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
"D:\spider-env\Scripts\python.exe" train_long.py %*
pause
