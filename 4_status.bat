@echo off
REM ==========================================================================
REM STEP 4 of 4  -  STATUS of the whole pipeline (read-only)
REM
REM Default: live view. It repaints the report every 15 seconds so you can
REM leave it open next to the training window and watch runs come in.
REM   any key     = refresh immediately
REM   Ctrl+C      = close
REM   4_status.bat once = single snapshot, waits for a key at the end
REM
REM Shows: runs trained / evaluated out of 27, whether a trainer or evaluator
REM is running, which runs were interrupted and are safe to resume, per-run
REM test scores, and the ETA to finish training.
REM
REM Model list and seeds come from the project's config, so this always
REM reflects what 1_train.bat will actually run.
REM ==========================================================================
setlocal
cd /d %~dp0

if /I "%~1"=="once" goto :once

:live
cls
echo ============================================================
echo  STEP 4/4  pipeline status   -   live, auto-refresh 15s
echo    any key = refresh now,  Ctrl+C = close
echo ============================================================
echo.
".venv\Scripts\python.exe" scripts\status.py
echo.
REM timeout aborts (errorlevel 1) when its input is redirected, which would
REM otherwise spin this loop flat out; ping is the sleep fallback.
timeout /t 15 >nul
if errorlevel 1 ping -n 16 127.0.0.1 >nul
goto :live

:once
echo ============================================================
echo  STEP 4/4  pipeline status
echo ============================================================
echo.
".venv\Scripts\python.exe" scripts\status.py
echo.
pause
endlocal
exit /b 0
