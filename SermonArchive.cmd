@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Archive.ps1" -Browser
if errorlevel 1 pause
