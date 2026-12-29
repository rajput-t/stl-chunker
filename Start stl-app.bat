@echo off
cd /d "%~dp0"
title stl-app
.venv\Scripts\python.exe -m stl_chunker.app
if errorlevel 1 pause
