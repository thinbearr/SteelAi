@echo off
rem Starts the Defect Inspector web app, then open http://127.0.0.1:8000
cd /d "%~dp0"
".venv\Scripts\python.exe" webapp\main.py
