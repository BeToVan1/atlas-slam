@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "scan=scans\keyframes_%RANDOM%_%RANDOM%"
echo Keep the camera supported and still until the first view is saved.
echo Then move slowly. Press Esc in the preview to finish.
"bin\atlas_keyframes.exe" "%scan%"
if errorlevel 1 (
    echo Check the messages above. Any completed views remain in %scan%.
    pause
    exit /b 1
)
echo Copy the whole %scan% folder to your desktop for reconstruction.
pause
