@echo off
set "SCRIPT_DIR=%~dp0"
start "Bot Control" powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%SCRIPT_DIR%BOT_CONTROL.ps1"
