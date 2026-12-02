@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_editor.ps1" -Gallery
if errorlevel 1 pause
