@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m scripts.first_account
if errorlevel 1 pause
