@echo off
cd /d "%~dp0"
python -c "import PyQt5, cv2, numpy, PIL" >nul 2>nul
if errorlevel 1 (
    echo [Error] Missing Python or dependencies: PyQt5, opencv-python, numpy, Pillow.
    pause
    exit /b 1
)
set "PYW="
for /f "delims=" %%I in ('python -c "import os,sys; p=os.path.join(os.path.dirname(sys.executable),'pythonw.exe'); print(p if os.path.isfile(p) else '')"') do set "PYW=%%I"
if defined PYW (
    start "" "%PYW%" "%~dp0app.py"
) else (
    python "%~dp0app.py"
    if errorlevel 1 pause
)
