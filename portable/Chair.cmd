@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist "bin\atlas_keyframes.exe" (
    echo Right-click the ATLAS ZIP, choose Extract All, then open Chair.cmd in the extracted ATLAS folder.
    pause
    exit /b 1
)
set "scan=scans\chair_%RANDOM%_%RANDOM%"
echo Left arm, 30 cm from the pivot. Point the camera straight ahead and keep the chair base fixed.
echo Start facing textured furniture. Stay still until the first view is saved.
echo Turn slowly in one direction. Keep turning through low depth. Press Esc after 370 degrees.
"bin\atlas_keyframes.exe" "%scan%" --left-chair
if errorlevel 1 (
    echo Check the messages above. Any completed views remain in %scan%.
    pause
    exit /b 1
)
echo Copy the whole %scan% folder to your desktop for reconstruction.
pause
