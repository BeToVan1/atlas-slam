@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "scan=scans\color_%RANDOM%_%RANDOM%"
echo Point the supported camera at a still scene. This saves a color photo and depth.
"bin\atlas_color.exe" "%scan%"
if errorlevel 1 (
    echo Capture failed. Check the messages above.
    pause
    exit /b 1
)
echo Copy the whole %scan% folder to your desktop for reconstruction.
pause
