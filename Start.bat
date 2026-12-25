@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv || goto fail
)
if not exist ".venv\installed.txt" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
    echo ready > ".venv\installed.txt"
)
".venv\Scripts\python.exe" app.py || goto fail
exit /b 0
:fail
echo Check Python 3.11, Python Launcher and your internet connection.
pause
exit /b 1
