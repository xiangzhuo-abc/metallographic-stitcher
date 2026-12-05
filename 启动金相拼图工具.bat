@echo off
cd /d "%~dp0"
python -c "import PyQt5, cv2, numpy, PIL" >nul 2>nul
if errorlevel 1 (
    echo [Error] Missing Python or dependencies: PyQt5, opencv-python, numpy, Pillow.
    pause
    exit /b 1
)
set "PYW="
for /f "delims=" %%I in ('where pythonw 2^>nul') do if not defined PYW set "PYW=%%I"
if defined PYW (
    start "" "%PYW%" "%~dp0app.py"
) else (
    python "%~dp0app.py"
    if errorlevel 1 pause
)
