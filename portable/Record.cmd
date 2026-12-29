@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OMP_NUM_THREADS=4"
set "OPENCV_LOG_LEVEL=ERROR"
set "DEPTHAI_LEVEL=error"
if not exist "scans" mkdir "scans"
set "mode="
if /i "%~1"=="pivot" (
    set "mode=--pivot"
    set "scan=scans\pivot_%RANDOM%_%RANDOM%.room"
    echo ATLAS fixed-position recorder
    echo Rest the camera over the swivel center. Leave it untouched until Gyro ready.
    echo Turn slowly in place. Do not walk or slide the chair.
) else (
    set "scan=scans\room_%RANDOM%_%RANDOM%.room"
    echo ATLAS room recorder
    echo Keep the camera still until the depth window shows Tracking.
    echo Move slowly with overlapping views.
)
echo Press Esc in the depth window to finish.
echo.
"bin\atlas_track.exe" --live --room-preview %mode% --room "%scan%"
if not "%ERRORLEVEL%"=="0" (
    echo Recording stopped with an error. Check the messages above.
    pause
    exit /b 1
)
echo Copy %scan% back to your desktop for reconstruction.
pause
