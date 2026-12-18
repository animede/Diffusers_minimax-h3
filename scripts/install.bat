@echo off
rem minimax-h3 installer for Windows. Runs scripts\install.ps1 regardless of the PowerShell execution policy.
rem   scripts\install.bat             basic install (venv + torch cu128 + requirements.txt)
rem   scripts\install.bat -LocalLLM   also fetch the prebuilt llama-server.exe for the built-in LLM
rem   scripts\install.bat -NoSage     skip SageAttention (prebuilt wheel, faster denoise on RTX 40 / 50 series)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
